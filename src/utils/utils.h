
/*******************************************************************************
 * Copyright 2019 AMADEUS. All rights reserved.
 * Author: Paolo Iannino
 *******************************************************************************/

#ifndef CPMML_UTILS_H
#define CPMML_UTILS_H

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "cPMML.h"
#include "java_format.h"
#include "lexical.h"
#include "miniz.h"

/**
 * @defgroup Utils
 *
 * Various utility functions, used also during model scoring.
 */
//@{
inline std::string to_lower(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(), ::tolower);

  return value;
}

/**
 * Strict, locale-independent conversion of an XSD double: the whole text,
 * less leading/trailing XML whitespace, must be the number (lexical.h). Throws
 * ParsingException otherwise -- InternalScore and the tester catch it by type
 * to mean "not a number".
 */
inline double to_double(const std::string_view value) {
  double parsed = 0.0;
  if (!lexical::parse_double(value, parsed))
    throw cpmml::ParsingException("\"" + std::string(value) + "\" is not a valid double");

  return parsed;
}

// Numbers become text through utils/java_format.h only: java::double_text,
// java::float_text, java::text(java::Number) or std::format("{}", ...). The
// fixed six-decimal double_to_string is gone (see the changelog).

/**
 * A prediction cPMML wrote as text, read back as a number: a segment's
 * prediction combined by its MiningModel, a KNN or anomaly-detection
 * intermediate. The text is java_format.h's, so "Infinity" reads, which the
 * XSD reader (::to_double) refuses. Throws ParsingException for text that is
 * not a number.
 */
inline double from_java_text(const std::string_view text) {
  double parsed = 0.0;
  if (!java::parse(text, parsed))
    throw cpmml::ParsingException("\"" + std::string(text) + "\" is not a number");

  return parsed;
}

template <class T>
std::string to_string(const T& value) {
  std::stringstream buffer;
  buffer.imbue(std::locale::classic());  // never format numbers through the host locale

  buffer << value;

  return buffer.str();
}

/**
 * Join [first, last) into "[a,b,c]", writing each element through `format`.
 *
 * The separator is decided by looking *back* at whether anything has been
 * written, not forward with a lookahead iterator. Every mkstring overload used
 * to open with `auto jt = values.cbegin(); jt++;`, which is undefined on an
 * empty container — there is no position past cbegin() to advance to — and the
 * empty case is reachable from every one of them.
 */
template <class It, class Format>
std::string join_bracketed(It first, It last, const std::string& separator, Format format) {
  std::stringstream buffer;

  buffer << "[";
  for (It it = first; it != last; ++it) {
    if (it != first) buffer << separator;
    buffer << format(*it);
  }
  buffer << "]";

  return buffer.str();
}

template <class T>
std::string mkstring(const std::vector<T>& values, const std::string& separator = ",") {
  return join_bracketed(values.cbegin(), values.cend(), separator, [](const T& v) -> const T& { return v; });
}

template <class T>
std::string mkstring(const std::set<T>& values, const std::string& separator = ",") {
  return join_bracketed(values.cbegin(), values.cend(), separator, [](const T& v) -> const T& { return v; });
}

template <class T, class H>
std::string mkstring(const std::unordered_set<T, H>& values, const std::string& separator = ",") {
  return join_bracketed(values.cbegin(), values.cend(), separator, [](const T& v) -> const T& { return v; });
}

template <class K, class V, class H>
std::string to_string(const std::unordered_map<K, V, H>& values, const std::string& separator = ",") {
  std::stringstream buffer;

  buffer << "{";
  auto it = values.cbegin();
  size_t j = 1;
  for (; it != values.cend(); it++, j++)
    buffer << "\"" << it->first << "\":\"" << it->second << (j == values.size() ? "\"" : "\"" + separator);

  buffer << "}";

  return buffer.str();
}

// Declared before the mkstring overload that calls it. The call names a
// std::pair, so ADL only reaches namespace std and the name has to be visible
// at the point of definition; it went unnoticed because that overload had no
// callers and so was never instantiated.
template <class T, class V>
std::string to_string(const std::pair<T, V>& value) {
  std::stringstream buffer;

  buffer << "{";
  buffer << "\"" << value.first << "\":\"" << value.second << "\"";
  buffer << "}";

  return buffer.str();
}

template <class T, class U>
std::string mkstring(const std::vector<std::pair<T, U>>& values, const std::string& separator = ",") {
  return join_bracketed(values.cbegin(), values.cend(), separator,
                        [](const std::pair<T, U>& v) { return to_string<T, U>(v); });
}

template <class K, class V>
std::vector<V> to_values(const std::unordered_map<K, V>& values) {
  std::vector<V> result;
  result.reserve(values.size());
  for (const auto& value : values) result.push_back(value.second);

  return result;
}

template <class K, class V>
std::vector<V> to_values(const std::map<K, V>& values) {
  std::vector<V> result;
  result.reserve(values.size());
  for (const auto& value : values) result.push_back(value.second);

  return result;
}

template <class K, class V>
std::vector<K> to_keys(const std::unordered_map<K, V>& values) {
  std::vector<K> result;
  result.reserve(values.size());
  for (const auto& value : values) result.push_back(value.first);

  return result;
}

// Interior empty tokens are dropped but the remainder was pushed
// unconditionally, so a trailing separator produced an empty last member --
// which for a PMML Array meant a phantom category. The remainder is now held to
// the same rule, with the empty input still yielding one empty token so callers
// that index parts[0] keep working.
inline std::vector<std::string> split(std::string value, const std::string& separator) {
  size_t pos = 0;
  std::string token;
  std::vector<std::string> tokens;

  while ((pos = value.find(separator)) != std::string::npos) {
    token = value.substr(0, pos);
    if (token.size() > 0) tokens.push_back(token);
    value.erase(0, pos + separator.length());
  }

  if (!value.empty() || tokens.empty()) tokens.push_back(value);

  return tokens;
}

/**
 * The content of a PMML Array, per the spec's own description:
 *
 *   "The content of Array is a blank separated sequence of values, multiple
 *    blanks are as good as one blank. String values may be enclosed within
 *    double quotes ", which are not considered to be part of the value. If a
 *    string value contains the double quote character ", then it must be
 *    escaped by a backslash character \ (that is the same escaping mechanism
 *    as used in C/C++)."
 *
 * so `ab  "a b"   "with \"quotes\" "` is the three values `ab`, `a b` and
 * `with "quotes" `. Splitting on blanks alone tore quoted values apart at every
 * space they contained, which is how a category named "New York" became two
 * categories that matched nothing.
 */
inline std::vector<std::string> parse_array(const std::string& value) {
  std::vector<std::string> tokens;
  size_t pos = 0;

  while (pos < value.size()) {
    while (pos < value.size() && std::isspace(static_cast<unsigned char>(value[pos]))) pos++;
    if (pos >= value.size()) break;

    std::string token;
    if (value[pos] == '"') {
      pos++;  // opening quote, not part of the value
      while (pos < value.size() && value[pos] != '"') {
        // A backslash escapes the next character; the spec names the double
        // quote, and C/C++ escaping makes \\ a literal backslash.
        if (value[pos] == '\\' && pos + 1 < value.size()) pos++;
        token += value[pos++];
      }
      if (pos < value.size()) pos++;  // closing quote
    } else {
      while (pos < value.size() && !std::isspace(static_cast<unsigned char>(value[pos]))) token += value[pos++];
    }
    tokens.push_back(std::move(token));
  }

  return tokens;
}

inline std::string remove_all(std::string value, char to_remove) {
  value.erase(std::remove(value.begin(), value.end(), to_remove), value.end());

  return value;
}

// Sentinel value indicating "missing/uninitialized".
// Must NOT be NaN (undefined under -ffast-math) and must NOT be a large magnitude
// value (would corrupt arithmetic when missing values leak through expressions).
// Using min() (~2.2e-308): a tiny positive value, indistinguishable from zero in
// real arithmetic, matching the original behavior.
inline constexpr double double_min() { return std::numeric_limits<double>::min(); }

inline bool is_double_min(double v) { return v == std::numeric_limits<double>::min(); }

// Heterogeneous hash for string-keyed maps: lets find() take a string_view
// without materialising a std::string. Value and Indexer each carried their own
// copy of this.
struct TransparentStringHash {
  using is_transparent = void;
  size_t operator()(std::string_view sv) const noexcept { return std::hash<std::string_view>{}(sv); }
};

static inline std::string& ltrim(std::string& s) {
  s.erase(s.begin(), std::find_if(s.begin(), s.end(), [](unsigned char c) { return !std::isspace(c); }));
  return s;
}

// trim from end
static inline std::string& rtrim(std::string& s) {
  s.erase(std::find_if(s.rbegin(), s.rend(), [](unsigned char c) { return !std::isspace(c); }).base(), s.end());
  return s;
}

// trim from both ends
static inline std::string& trim(std::string& s) { return ltrim(rtrim(s)); }

// The file's bytes, read in blocks. It used to be read through an
// istreambuf_iterator, one byte per iteration of a loop that kept its
// iterator and the vector's end on the stack: a third or more of the load of
// a large document, and 1.3x slower on one 16-byte position of the stack in
// 4 KiB (arm64 macOS; the load-gate hazard of typed-core.md §6.4 item 8,
// which design commit P5 met with HousingRF* and the random forests).
static inline std::vector<char> read_xml(const std::string& filepath) {
  std::ifstream file(filepath, std::ios::binary);
  if (!file) throw cpmml::ParsingException("Input file " + filepath + " cannot be opened");
  std::vector<char> data(std::size_t{1} << 16);
  std::size_t used = 0;
  while (file.read(data.data() + used, static_cast<std::streamsize>(data.size() - used))) {
    used = data.size();
    data.resize(data.size() * 2);
  }
  if (file.bad()) throw cpmml::ParsingException("Input file " + filepath + " could not be read");
  used += static_cast<std::size_t>(file.gcount());
  data.resize(used);
  data.push_back('\0');

  return data;
}

static inline void mz_reader_error(mz_zip_archive* zip_archive, const std::string& message) {
  mz_zip_reader_end(zip_archive);
  throw cpmml::ParsingException("unzip - err: " + message);
}

// The document of an opened archive: its first entry, inflated, with a NUL
// after it. One archive, one document: an archive without an entry, or whose
// first entry is a directory, is not a model. Shared by the file and the
// memory readers (read_zip, read_zip_memory), so an archive gives the same
// bytes and the same errors whatever it was read from (P6.47).
static inline std::vector<char> read_zip_entry(mz_zip_archive* zip_archive) {
  size_t inflated_size;
  void* p;

  if (mz_zip_reader_get_num_files(zip_archive) < 1) mz_reader_error(zip_archive, "no file in archive");
  if (mz_zip_reader_is_file_a_directory(zip_archive, 0)) mz_reader_error(zip_archive, "directory in archive");
  if ((p = mz_zip_reader_extract_to_heap(zip_archive, 0, &inflated_size, 0)) == NULL)
    mz_reader_error(zip_archive, "decompressing");
  std::vector<char> data((char*)p, (char*)p + inflated_size);
  data.push_back('\0');

  mz_free(p);
  mz_zip_reader_end(zip_archive);

  return data;
}

static inline std::vector<char> read_zip(const std::string& filepath) {
  mz_zip_archive zip_archive;

  memset(&zip_archive, 0, sizeof(zip_archive));
  // mz_zip_reader_init_file returns mz_bool, not a stream status. It compared
  // against MZ_STREAM_END, which is 1 and so happened to agree with MZ_TRUE --
  // the right answer for the wrong reason, and wrong the moment miniz renumbers
  // its status enum.
  if (!mz_zip_reader_init_file(&zip_archive, filepath.c_str(), 0))
    throw cpmml::ParsingException("unzip - err: reading archive");

  return read_zip_entry(&zip_archive);
}

// An archive held in memory (Model::from_buffer, from_stream). miniz reads
// the caller's bytes in place while the entry is inflated; the document
// returned is a copy, so the caller's buffer is not used after this returns.
static inline std::vector<char> read_zip_memory(const char* data, const std::size_t size) {
  mz_zip_archive zip_archive;

  memset(&zip_archive, 0, sizeof(zip_archive));
  if (!mz_zip_reader_init_mem(&zip_archive, data, size, 0))
    throw cpmml::ParsingException("unzip - err: reading archive");

  return read_zip_entry(&zip_archive);
}

// Whether `data` starts as a zip archive does: the local file header
// signature, "PK\3\4" (APPNOTE.TXT 4.3.7, "local file header signature
// 4 bytes (0x04034b50)"), which every archive holding an entry starts with,
// or the end of central directory signature, "PK\5\6" (APPNOTE.TXT 4.3.16,
// "end of central dir signature 4 bytes (0x06054b50)"), which an archive
// without an entry starts with, so that it is refused as Model(path, true)
// refuses it ("no file in archive"), not as text that is not XML. An XML
// document cannot start with "PK": its first character is '<', a byte order
// mark or a blank (XML 1.0 §2.1, document ::= prolog element Misc*).
static inline bool is_zip_archive(const char* data, const std::size_t size) {
  return size >= 4 && data[0] == 'P' && data[1] == 'K' &&
         ((data[2] == '\x03' && data[3] == '\x04') || (data[2] == '\x05' && data[3] == '\x06'));
}

// The document held by `size` bytes at `data` (Model::from_buffer): the
// inflated first entry of a zip archive (is_zip_archive), otherwise the bytes
// themselves, the XML text. Either way a copy with a NUL after it, the shape
// read_file gives, so ModelBuilder::build reads the same bytes whatever the
// source; the caller's buffer may be freed as soon as this returns.
static inline std::vector<char> read_buffer(const char* data, const std::size_t size) {
  if (size == 0) throw cpmml::ParsingException("cannot load a model from an empty buffer");
  if (data == nullptr) throw cpmml::ParsingException("cannot load a model from a null buffer");
  if (is_zip_archive(data, size)) return read_zip_memory(data, size);
  std::vector<char> document(data, data + size);
  document.push_back('\0');

  return document;
}

// The document a stream holds, read to its end (Model::from_stream), then
// read as read_buffer reads bytes. A stream that cannot be read from the
// start (failbit or badbit set) is not a document. The bytes are read through
// the stream's buffer (rdbuf()->sgetn, from its current position until it
// gives no more), not through std::istream::read: read sets eofbit and
// failbit at the end, which throws std::ios_base::failure from a stream
// whose exceptions mask names them, so a valid document would not load from
// such a stream. Reading through the buffer, the mask never fires: the
// stream's state bits are left as they were (good) and its buffer is at its
// end, so the caller's next read sets eofbit. A buffer that throws while it
// is read is a stream that fails while the model is read.
static inline std::vector<char> read_stream(std::istream& in) {
  if (!in) throw cpmml::ParsingException("cannot load a model from a stream in a failed state");
  std::streambuf* const buffer = in.rdbuf();
  if (buffer == nullptr) throw cpmml::ParsingException("cannot load a model from a stream in a failed state");
  std::vector<char> data(std::size_t{1} << 16);
  std::size_t used = 0;
  try {
    for (;;) {
      const std::streamsize got = buffer->sgetn(data.data() + used, static_cast<std::streamsize>(data.size() - used));
      if (got <= 0) break;
      used += static_cast<std::size_t>(got);
      if (used == data.size()) data.resize(data.size() * 2);
    }
  } catch (...) {
    throw cpmml::ParsingException("the stream failed while the model was read");
  }
  if (used == 0) throw cpmml::ParsingException("cannot load a model from an empty stream");

  return read_buffer(data.data(), used);
}

static inline bool file_exists(const std::string& name) {
  std::ifstream f(name.c_str());
  return f.good();
}

static inline std::vector<char> read_file(const std::string& filepath, const bool zipped) {
  if (!file_exists(filepath)) throw cpmml::ParsingException("Input file " + filepath + " does not exist");

  if (zipped) return read_zip(filepath);

  return read_xml(filepath);
}

// Thousands separators for a count in a report ("1,234,567"; the benchmark's
// records per second). Not a value of a model: those are written by
// java_format.h.
inline std::string format_int(const int& value) {
  std::string digits = std::to_string(value);
  const size_t first = digits[0] == '-' ? 1 : 0;
  for (size_t i = digits.size(); i > first + 3; i -= 3) digits.insert(i - 3, ",");

  return digits;
}

//}@
#endif
