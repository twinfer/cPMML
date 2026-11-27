/*******************************************************************************
 * Loading from memory and from a stream (docs/design/typed-core.md P6.47,
 * decision (19a)).
 *
 * Usage: load_sources.exe <data dir> [<scratch dir>]
 *
 * Every fixture of <data dir> (model/<name>.zip with a dataset/<name>.csv) is
 * loaded in each way a caller can and dumped as pmml_tester.exe --dump dumps
 * it (run_dump, the same code): by path, the zip (Model(path, true)); by path,
 * the XML (Model(path, false) over the inflated entry, written to <scratch
 * dir>, default "."); Model::from_buffer over the zip's bytes and over the
 * XML's bytes; from_buffer(std::string_view) over the XML; Model::from_stream
 * over the zip file (a binary ifstream) and over the XML (an
 * istringstream). A model that does not load dumps as "LOAD-ERROR:
 * <message>" (and an exception of the dump after a load as "DUMP-ERROR:"), so
 * a document's load errors and their messages are compared
 * too. Every source must give the path's dump, byte for byte: ModelBuilder
 * has one load after the bytes are read.
 *
 * The buffers are overwritten and freed before the model scores, so a model
 * that kept a view of the caller's memory scores garbage (and an ASan build
 * reports the use).
 *******************************************************************************/

// The tester's checking modes (run_score and the others) are not used here.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#define PMML_TESTER_NO_MAIN
#include "pmml_tester.cc"
#pragma GCC diagnostic pop

#include <filesystem>
#include <functional>
#include <iterator>
#include <optional>
using Loader = std::function<cpmml::Model()>;

static std::string dump_of(const Loader& load, const std::string& zip, const std::string& csv) {
  std::ostringstream out;
  std::optional<cpmml::Model> model;
  try {
    model.emplace(load());
  } catch (const std::exception& e) {
    return std::string("LOAD-ERROR: ") + e.what() + "\n";
  }
  // An exception after a successful load is the dump's, not the load's.
  try {
    run_dump(*model, zip, csv, out);
  } catch (const std::exception& e) {
    return out.str() + "DUMP-ERROR: " + e.what() + "\n";
  }
  return out.str();
}

// The bytes `fill` gives, handed to `load`, then overwritten and freed.
static cpmml::Model load_and_free(const std::vector<char>& bytes,
                                  const std::function<cpmml::Model(const std::vector<char>&)>& load) {
  auto copy = std::make_unique<std::vector<char>>(bytes);
  cpmml::Model model = load(*copy);
  std::fill(copy->begin(), copy->end(), '#');
  copy.reset();
  return model;
}

static int run_compare_sources(const std::string& data_dir, const std::string& scratch) {
  namespace fs = std::filesystem;
  std::vector<fs::path> zips;
  for (const auto& entry : fs::directory_iterator(fs::path(data_dir) / "model"))
    if (entry.path().extension() == ".zip" &&
        fs::exists(fs::path(data_dir) / "dataset" / (entry.path().stem().string() + ".csv")))
      zips.push_back(entry.path());
  std::sort(zips.begin(), zips.end());
  if (zips.empty()) {
    std::cerr << "no fixture under " << data_dir << "\n";
    return -1;
  }

  int failures = 0;
  std::size_t loads = 0, load_errors = 0;
  for (const auto& zip_path : zips) {
    const std::string zip = zip_path.string();
    const std::string csv = (fs::path(data_dir) / "dataset" / (zip_path.stem().string() + ".csv")).string();

    std::ifstream zip_file(zip, std::ios::binary);
    const std::vector<char> zip_bytes((std::istreambuf_iterator<char>(zip_file)), std::istreambuf_iterator<char>());
    std::vector<char> xml_bytes = read_file(zip, true);  // the entry, a NUL after it
    xml_bytes.pop_back();
    const fs::path xml_path = fs::path(scratch) / (zip_path.stem().string() + ".sources.xml");
    {
      std::ofstream xml_file(xml_path, std::ios::binary);
      xml_file.write(xml_bytes.data(), static_cast<std::streamsize>(xml_bytes.size()));
    }

    const std::vector<std::pair<std::string, Loader>> sources = {
        {"path zip", [&] { return cpmml::Model(zip, true); }},
        {"path xml", [&] { return cpmml::Model(xml_path.string(), false); }},
        {"buffer zip",
         [&] {
           return load_and_free(
               zip_bytes, [](const std::vector<char>& b) { return cpmml::Model::from_buffer(b.data(), b.size()); });
         }},
        {"buffer xml",
         [&] {
           return load_and_free(
               xml_bytes, [](const std::vector<char>& b) { return cpmml::Model::from_buffer(b.data(), b.size()); });
         }},
        {"string_view xml",
         [&] {
           auto text = std::make_unique<std::string>(xml_bytes.begin(), xml_bytes.end());
           cpmml::Model model = cpmml::Model::from_buffer(*text);
           std::fill(text->begin(), text->end(), '#');
           text.reset();
           return model;
         }},
        {"stream zip",
         [&] {
           std::ifstream in(zip, std::ios::binary);
           return cpmml::Model::from_stream(in);
         }},
        {"stream xml",
         [&] {
           std::istringstream in(std::string(xml_bytes.begin(), xml_bytes.end()));
           return cpmml::Model::from_stream(in);
         }},
    };

    const std::string expected = dump_of(sources[0].second, zip, csv);
    if (expected.rfind("LOAD-ERROR: ", 0) == 0) load_errors++;
    for (std::size_t i = 1; i < sources.size(); i++) {
      loads++;
      const std::string got = dump_of(sources[i].second, zip, csv);
      if (got != expected) {
        failures++;
        std::cerr << "FAIL " << zip_path.stem().string() << ": " << sources[i].first << " differs from "
                  << sources[0].first << "\n  " << sources[0].first << ": " << expected.substr(0, 300) << "\n  "
                  << sources[i].first << ": " << got.substr(0, 300) << "\n";
      }
    }
    fs::remove(xml_path);
  }
  std::cout << zips.size() << " fixtures (" << load_errors << " that do not load), " << loads
            << " loads from other sources, " << failures << " differ from the path's dump\n";
  return failures == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: load_sources.exe <data dir> [<scratch dir>]\n";
    return 2;
  }
  try {
    return run_compare_sources(argv[1], argc >= 3 ? argv[2] : ".");
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return -1;
  }
}
