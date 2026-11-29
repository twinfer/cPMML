/*******************************************************************************
 * The strict lexical reader (src/utils/lexical.h) and what is built on it.
 *
 *   1. The reader itself: XSD double/integer/boolean, whole text, XML
 *      whitespace only, locale-independent.
 *   2. XmlNode's typed getters: a malformed attribute is a load error, an
 *      absent one takes the default or fails when required.
 *   3. Documents that loaded before and must not: p-parameter="3abc" and kin.
 *   4. Input values that do not read as their field's dataType, under the
 *      invalidValueTreatments that end the record (returnInvalid, and asIs with
 *      nothing to keep) -- the cases a fixture CSV cannot express. Expected
 *      behaviour is JPMML 1.7.7's, probed per row with
 *      pmml-evaluator-example-executable-1.7.7.jar: it throws
 *      "Field "d" cannot accept invalid value "5abc"" (returnInvalid) and
 *      NumberFormatException (asIs). Where JPMML departs from the XSD lexical
 *      space the spec defines PMML values over, the spec is followed and the
 *      case says so.
 *   5. Names and scopes, decided by the binder at load (typed-core P2.1,
 *      bind/load_scope.h): FieldScope.html's errors fail the load and name
 *      the field; the clashes real documents contain still load; an invalid
 *      input names its field (B45).
 *   6. Constant typing (typed-core P2.3): typed text read strictly, untyped
 *      text inferred or inherited from the built-in's parameter (S2).
 *   7. Surrogate predicates (typed-core P2.8b3): an error from an operand is
 *      not UNKNOWN; it ends the record as it would outside the surrogate.
 *   8. The condition of `if` is boolean (typed-core P4.3c, B53): a number or
 *      string condition fails the load.
 *   9. An element's text is all its character data (typed-core P6.20, B72):
 *      text split by a comment or a PI, or partly in a CDATA section, is
 *      read whole, by the engine and by the binder alike.
 *
 * Exit status is the number of failed checks.
 *******************************************************************************/

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <locale>
#include <map>
#include <optional>
#include <pugixml.hpp>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "cPMML.h"
#include "core/datadictionary.h"  // first: predicate.h does not compile as the first of its cycle
#include "core/fastpredicate.h"
#include "bind/binder.h"
#include "core/modelbuilder.h"
#include "core/xmlnode.h"
#include "utils/lexical.h"
#include "utils/utils.h"
#include "utils/xml_text.h"

static int failures = 0;

#define CHECK(cond)                                                                  \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << "  " << #cond << "\n";  \
      ++failures;                                                                    \
    }                                                                                \
  } while (0)

template <class E>
static bool throws(const std::function<void()>& call) {
  try {
    call();
  } catch (const E&) {
    return true;
  } catch (...) {
    return false;
  }
  return false;
}

static bool reads_double(const std::string& text, double expected) {
  double parsed = 0.0;
  if (!lexical::parse_double(text, parsed)) return false;
  if (std::isnan(expected)) return std::isnan(parsed);
  return parsed == expected && std::signbit(parsed) == std::signbit(expected);
}

static bool rejects_double(const std::string& text) {
  double parsed = 0.0;
  return !lexical::parse_double(text, parsed);
}

// ---- 1. the reader ----------------------------------------------------------

static void xsd_double() {
  const double inf = std::numeric_limits<double>::infinity();

  CHECK(reads_double("5", 5));
  CHECK(reads_double("+5", 5));
  CHECK(reads_double("-5", -5));
  CHECK(reads_double("5.", 5));
  CHECK(reads_double(".5", 0.5));
  CHECK(reads_double("-.5e1", -5));
  CHECK(reads_double("1e2", 100));
  CHECK(reads_double("1E+2", 100));
  CHECK(reads_double("1e-2", 0.01));
  CHECK(reads_double("007.50", 7.5));
  CHECK(reads_double("-0", -0.0));
  CHECK(reads_double("INF", inf));
  CHECK(reads_double("-INF", -inf));
  CHECK(reads_double("NaN", std::numeric_limits<double>::quiet_NaN()));
  // D30: XSD 1.1 §3.3.5.2, "the literals 'INF', '+INF', '-INF', and 'NaN'"
  // (XSD 1.0 had no +INF; JPMML 1.7.7 refuses it: NumberFormatException).
  // Case-sensitive like the others, and only INF takes a '+'.
  CHECK(reads_double("+INF", inf));
  CHECK(reads_double(" +INF\n", inf));
  CHECK(rejects_double("+inf"));
  CHECK(rejects_double("+Infinity"));
  CHECK(rejects_double("+NaN"));
  CHECK(rejects_double("-NaN"));
  CHECK(rejects_double("++INF"));
  CHECK(rejects_double("+-INF"));
  CHECK(rejects_double("+ INF"));

  // XML whitespace around the value is insignificant; inside it is not.
  CHECK(reads_double(" 5 ", 5));
  CHECK(reads_double("\t\r\n5\n", 5));
  CHECK(rejects_double("5 5"));
  CHECK(rejects_double("- 5"));
  CHECK(rejects_double("\v5"));  // not XML whitespace

  // Out of the double range is still a double: it rounds (XSD 1.1, Java).
  CHECK(reads_double("1.5e400", inf));
  CHECK(reads_double("-1.5e400", -inf));
  CHECK(reads_double("1e-400", 0.0));
  CHECK(reads_double("-1e-400", -0.0));
  CHECK(reads_double("1e99999999999999999999", inf));
  CHECK(reads_double("0.0000001e-99999999999999999999", 0.0));
  CHECK(reads_double("0e99999", 0.0));
  CHECK(reads_double("1e-310", 1e-310));  // subnormal, not underflow

  // The text the old reader accepted by stopping early, or through stod/strtod.
  CHECK(rejects_double("3abc"));
  CHECK(rejects_double("5abc"));
  CHECK(rejects_double("1e"));
  CHECK(rejects_double("1e+"));
  CHECK(rejects_double("."));
  CHECK(rejects_double("+"));
  CHECK(rejects_double(""));
  CHECK(rejects_double("   "));
  CHECK(rejects_double("1,5"));
  CHECK(rejects_double("1_0"));
  CHECK(rejects_double("0x10"));
  CHECK(rejects_double("++5"));
  CHECK(rejects_double("+-5"));
  // The spellings below are Java's or C's, which JPMML accepts for an input
  // value through Double.parseDouble but not in an attribute. The XSD
  // lexical space wins.
  CHECK(rejects_double("inf"));
  CHECK(rejects_double("Infinity"));
  CHECK(rejects_double("nan"));
  CHECK(rejects_double("1d"));
  CHECK(rejects_double("1f"));
}

static void xsd_integer() {
  long parsed = 0;
  CHECK(lexical::parse_long("42", parsed) && parsed == 42);
  CHECK(lexical::parse_long("+42", parsed) && parsed == 42);
  CHECK(lexical::parse_long("-42", parsed) && parsed == -42);
  CHECK(lexical::parse_long(" 7\n", parsed) && parsed == 7);
  CHECK(!lexical::parse_long("3.0", parsed));
  CHECK(!lexical::parse_long("3abc", parsed));
  CHECK(!lexical::parse_long("1e2", parsed));
  CHECK(!lexical::parse_long("", parsed));
  CHECK(!lexical::parse_long("-", parsed));
  CHECK(!lexical::parse_long("+-1", parsed));
  CHECK(!lexical::parse_long("99999999999999999999999", parsed));  // well-formed, but not a long

  double as_double = 0.0;
  CHECK(lexical::parse_integer_as_double("-3", as_double) && as_double == -3);
  CHECK(lexical::parse_integer_as_double("99999999999999999999999", as_double) && as_double == 1e23);
  CHECK(!lexical::parse_integer_as_double("3.5", as_double));
  CHECK(!lexical::parse_integer_as_double("3.0", as_double));
  CHECK(!lexical::parse_integer_as_double("INF", as_double));
  CHECK(!lexical::parse_integer_as_double("NaN", as_double));
}

static void xsd_boolean() {
  bool parsed = false;
  CHECK(lexical::parse_boolean("true", parsed) && parsed);
  CHECK(lexical::parse_boolean("1", parsed) && parsed);
  CHECK(lexical::parse_boolean("false", parsed) && !parsed);
  CHECK(lexical::parse_boolean("0", parsed) && !parsed);
  CHECK(lexical::parse_boolean(" true ", parsed) && parsed);
  CHECK(!lexical::parse_boolean("TRUE", parsed));
  CHECK(!lexical::parse_boolean("True", parsed));
  CHECK(!lexical::parse_boolean("yes", parsed));
  CHECK(!lexical::parse_boolean("2", parsed));
  CHECK(!lexical::parse_boolean("1.0", parsed));
  CHECK(!lexical::parse_boolean("", parsed));
}

// A host that installs a comma-decimal locale must not change what is read.
static void locale_independent() {
  const char* names[] = {"de_DE.UTF-8", "de_DE", "fr_FR.UTF-8"};
  const char* installed = nullptr;
  for (const char* name : names)
    if (std::setlocale(LC_ALL, name)) {
      installed = name;
      break;
    }
  if (!installed) {
    std::cout << "no comma-decimal locale on this host; locale check skipped\n";
    return;
  }
  CHECK(reads_double("1.5", 1.5));
  CHECK(rejects_double("1,5"));
  CHECK(to_double("2.25") == 2.25);
  std::setlocale(LC_ALL, "C");
}

// ---- 2. XmlNode typed getters -----------------------------------------------

static void typed_getters() {
  pugi::xml_document doc;
  doc.load_string(R"(<E d=" 2.5 " bad="3abc" l="7" lbad="7.0" b="1" bbad="yes" bcase="TRUE" s="null" e=""/>)");
  const XmlNode node(doc.child("E"));

  CHECK(node.required_double_attribute("d") == 2.5);
  CHECK(node.get_double_attribute("d", 9) == 2.5);
  CHECK(node.get_double_attribute("absent", 9) == 9);
  CHECK(node.optional_double_attribute("d") == 2.5);
  CHECK(!node.optional_double_attribute("absent"));
  CHECK(throws<cpmml::ParsingException>([&] { node.required_double_attribute("absent"); }));
  CHECK(throws<cpmml::ParsingException>([&] { node.required_double_attribute("bad"); }));
  CHECK(throws<cpmml::ParsingException>([&] { node.get_double_attribute("bad", 9); }));
  CHECK(throws<cpmml::ParsingException>([&] { node.optional_double_attribute("bad"); }));

  CHECK(node.required_long_attribute("l") == 7);
  CHECK(node.get_long_attribute("absent", 3) == 3);
  CHECK(node.optional_long_attribute("l") == 7L);
  CHECK(!node.optional_long_attribute("absent"));
  CHECK(throws<cpmml::ParsingException>([&] { node.optional_long_attribute("lbad"); }));
  CHECK(throws<cpmml::ParsingException>([&] { node.required_long_attribute("lbad"); }));
  CHECK(throws<cpmml::ParsingException>([&] { node.get_long_attribute("lbad", 3); }));

  CHECK(node.required_bool_attribute("b"));
  CHECK(node.get_bool_attribute("absent", true));
  CHECK(!node.get_bool_attribute("absent", false));
  CHECK(throws<cpmml::ParsingException>([&] { node.get_bool_attribute("bbad", false); }));
  CHECK(throws<cpmml::ParsingException>([&] { node.get_bool_attribute("bcase", false); }));
  CHECK(throws<cpmml::ParsingException>([&] { node.required_bool_attribute("absent"); }));

  // Text attributes (CODE_REVIEW.md R1): the text "null" is a value like any
  // other, and absence is told apart from it and from the empty text.
  CHECK(node.required_attribute("s") == "null");
  CHECK(node.optional_attribute("s") == std::string("null"));
  CHECK(node.optional_attribute("e") == std::string(""));
  CHECK(!node.optional_attribute("absent"));
  CHECK(node.get_attribute("absent", "dflt") == "dflt");
  CHECK(node.get_attribute("s", "dflt") == "null");
  CHECK(throws<cpmml::ParsingException>([&] { node.required_attribute("absent"); }));
}

// ---- 3. documents that must not load ----------------------------------------

static int file_counter = 0;

static std::string write_document(const std::string& body) {
  const std::string path = "strict_parse_" + std::to_string(file_counter++) + ".pmml";
  std::ofstream out(path);
  out << body;
  return path;
}

static bool loads(const std::string& document) {
  const std::string path = write_document(document);
  bool ok = true;
  try {
    cpmml::Model model(path, false);
  } catch (const cpmml::ParsingException&) {
    ok = false;
  }
  std::remove(path.c_str());
  return ok;
}

static std::string regression(const std::string& mining_field_attrs, const std::string& coefficient = "2",
                              const std::string& model_attrs = "") {
  return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="d" optype="continuous" dataType="double"/>
    <DataField name="i" optype="continuous" dataType="integer"/>
    <DataField name="b" optype="categorical" dataType="boolean"/>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <RegressionModel functionName="regression")" +
         model_attrs + R"(>
    <MiningSchema>
      <MiningField name="d")" +
         mining_field_attrs + R"(/>
      <MiningField name="i")" +
         mining_field_attrs + R"(/>
      <MiningField name="b")" +
         mining_field_attrs + R"(/>
      <MiningField name="y" usageType="target"/>
    </MiningSchema>
    <RegressionTable intercept="0">
      <NumericPredictor name="d" coefficient=")" +
         coefficient + R"("/>
      <NumericPredictor name="i" coefficient="10"/>
    </RegressionTable>
  </RegressionModel>
</PMML>)";
}

static std::string minkowski(const std::string& p) {
  return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary><DataField name="x" optype="continuous" dataType="double"/></DataDictionary>
  <ClusteringModel functionName="clustering" modelClass="centerBased" numberOfClusters="2">
    <MiningSchema><MiningField name="x"/></MiningSchema>
    <ComparisonMeasure kind="distance"><minkowski p-parameter=")" +
         p + R"("/></ComparisonMeasure>
    <ClusteringField field="x"/>
    <Cluster id="a"><Array n="1" type="real">0</Array></Cluster>
    <Cluster id="b"><Array n="1" type="real">10</Array></Cluster>
  </ClusteringModel>
</PMML>)";
}

static void malformed_documents() {
  // Sanity: the well-formed versions load.
  CHECK(loads(regression("")));
  CHECK(loads(minkowski("3")));
  CHECK(loads(minkowski(" 3 ")));

  // JPMML 1.7.7: "Required attribute minkowski@p-parameter is not defined" --
  // it reads a malformed value as no value. The old reader took "3abc" as 3.
  CHECK(!loads(minkowski("3abc")));
  CHECK(!loads(minkowski("abc")));
  // JPMML 1.7.7: "Required attribute NumericPredictor@c..." for each of these.
  CHECK(!loads(regression("", "3abc")));
  CHECK(!loads(regression("", "abc")));
  CHECK(!loads(regression("", "1d")));
  CHECK(!loads(regression("", "inf")));
  CHECK(!loads(regression("", "0x2")));
  CHECK(loads(regression("", "INF")));
  CHECK(loads(regression("", "+INF")));  // D30 (JPMML: NumberFormatException)
  CHECK(!loads(regression("", "+inf")));
  CHECK(loads(regression("", "NaN")));
  CHECK(loads(regression("", "+2")));
  // A required attribute that is absent: NumericPredictor/@coefficient.
  std::string no_coefficient = regression("");
  no_coefficient.erase(no_coefficient.find(R"( coefficient="2")"), std::string(R"( coefficient="2")").size());
  CHECK(!loads(no_coefficient));
  // isScorable is an XSD boolean. JPMML 1.7.7 scores isScorable="yes" and
  // "TRUE" (JAXB's lenient boolean); the spec's lexical space does not have
  // them, so they are load errors here.
  CHECK(loads(regression("", "2", R"( isScorable="1")")));
  CHECK(!loads(regression("", "2", R"( isScorable="yes")")));
  CHECK(!loads(regression("", "2", R"( isScorable="TRUE")")));
  // asValue with nothing to replace with; JPMML loads it and fails on the
  // first invalid input instead. A malformed replacement likewise.
  CHECK(!loads(regression(R"( invalidValueTreatment="asValue")")));
  CHECK(!loads(regression(R"( invalidValueTreatment="asValue" invalidValueReplacement="x7")")));
  // P6.26 (B31). MiningSchema.html: "At least one of those values is
  // required when outlierTreatmentMethod="asExtremeValues" or
  // outlierTreatmentMethod="asMissingValues"". One bound is enough; neither
  // is a load error (JPMML 1.7.7 refuses it with "Element MiningField is not
  // valid" only when the model uses the field); asIs, explicit or by default,
  // needs none.
  CHECK(!loads(regression(R"( outliers="asExtremeValues")")));
  CHECK(!loads(regression(R"( outliers="asMissingValues")")));
  CHECK(loads(regression(R"( outliers="asIs")")));
  CHECK(loads(regression(R"( outliers="asExtremeValues" lowValue="2")")));
  CHECK(loads(regression(R"( outliers="asExtremeValues" highValue="2")")));
  CHECK(loads(regression(R"( outliers="asMissingValues" lowValue="2")")));
  CHECK(loads(regression(R"( outliers="asMissingValues" highValue="2")")));
  CHECK(loads(regression(R"( lowValue="2")")));
  // A segment MiningField that names no DataField (the enclosing model's
  // DerivedField) is checked too.
  {
    const std::string segment_doc = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <MiningModel functionName="regression">
    <MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>
    <LocalTransformations>
      <DerivedField name="z" optype="continuous" dataType="double"><FieldRef field="x"/></DerivedField>
    </LocalTransformations>
    <Segmentation multipleModelMethod="sum">
      <Segment><True/>
        <RegressionModel functionName="regression">
          <MiningSchema><MiningField name="z"BOUNDS/><MiningField name="y" usageType="target"/></MiningSchema>
          <RegressionTable intercept="0"><NumericPredictor name="z" coefficient="1"/></RegressionTable>
        </RegressionModel>
      </Segment>
    </Segmentation>
  </MiningModel>
</PMML>)";
    const auto with = [&segment_doc](const std::string& bounds) {
      std::string d = segment_doc;
      d.replace(d.find("BOUNDS"), 6, bounds);
      return d;
    };
    CHECK(loads(with("")));
    CHECK(loads(with(R"( outliers="asExtremeValues" highValue="3")")));
    CHECK(!loads(with(R"( outliers="asExtremeValues")")));
    CHECK(!loads(with(R"( outliers="asMissingValues")")));
  }
  // Element text goes through the same reader: an Array member "1x".
  std::string bad_array = minkowski("3");
  bad_array.replace(bad_array.find(">10<"), 4, ">10x<");
  CHECK(!loads(bad_array));
}

static cpmml::Model load(const std::string& document);

// An absent attribute that a reader needs is a load error, not the text "null"
// (CODE_REVIEW.md R1). The base build loaded the RegressionTable and
// DerivedField documents, reading that text; it already refused the
// SimplePredicate without value.
static void absent_attributes() {
  const std::string head = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" optype="categorical" dataType="string"><Value value="a"/><Value value="b"/></DataField>
  </DataDictionary>)";
  const std::string schema = R"(<MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>)";

  // Regression.html: for a categorical target "each one must have the
  // attribute targetCategory defined with a unique value".
  const auto classification = [&](const std::string& second_table) {
    return head + R"(<RegressionModel functionName="classification" normalizationMethod="softmax">)" + schema +
           R"(<RegressionTable intercept="0" targetCategory="a"><NumericPredictor name="x" coefficient="1"/></RegressionTable>)" +
           second_table + "</RegressionModel></PMML>";
  };
  CHECK(loads(classification(R"(<RegressionTable intercept="0" targetCategory="b"/>)")));
  CHECK(!loads(classification(R"(<RegressionTable intercept="0"/>)")));

  // Predicates.html: value is required by every operator but isMissing and
  // isNotMissing.
  const auto tree = [&](const std::string& predicate) {
    return head + R"(<TreeModel functionName="classification">)" + schema +
           R"(<Node score="a"><True/><Node score="b">)" + predicate + "</Node></Node></TreeModel></PMML>";
  };
  CHECK(loads(tree(R"(<SimplePredicate field="x" operator="lessThan" value="1"/>)")));
  CHECK(loads(tree(R"(<SimplePredicate field="x" operator="isMissing"/>)")));
  CHECK(!loads(tree(R"(<SimplePredicate field="x" operator="lessThan"/>)")));

  // A TransformationDictionary DerivedField is referenced by its name.
  const auto derived = [&](const std::string& name_attr) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary><DataField name="x" optype="continuous" dataType="double"/><DataField name="y" optype="continuous" dataType="double"/></DataDictionary>
  <TransformationDictionary><DerivedField)" +
           name_attr + R"( optype="continuous" dataType="double"><FieldRef field="x"/></DerivedField></TransformationDictionary>
  <RegressionModel functionName="regression"><MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>
    <RegressionTable intercept="0"><NumericPredictor name="x" coefficient="1"/></RegressionTable></RegressionModel>
</PMML>)";
  };
  CHECK(loads(derived(R"( name="d")")));
  CHECK(!loads(derived("")));

  // TimeSeriesModel.html: a known point needs value, and "In addition, time
  // or index must be used." The history is ordered by index, or by time when
  // no point has an index: the same series given by time, out of document
  // order, forecasts the same as by index.
  const auto arima = [](const std::string& points) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary><DataField name="ts" optype="continuous" dataType="double"/></DataDictionary>
  <TimeSeriesModel functionName="timeSeries" bestFit="ARIMA"><MiningSchema><MiningField name="ts" usageType="target"/></MiningSchema>
    <TimeSeries usage="original">)" +
           points + R"(</TimeSeries>
    <ARIMA constantTerm="0" predictionMethod="conditionalLeastSquares"><NonseasonalComponent p="2" d="0" q="0">
      <AR><Array n="2" type="real">0.5 0.25</Array></AR></NonseasonalComponent></ARIMA>
  </TimeSeriesModel></PMML>)";
  };
  const auto forecast = [&](const std::string& points) {
    cpmml::Input args;
    args["horizon"] = 2;
    return load(arima(points)).evaluate(args).series();
  };
  // y[t+1] = 0.5 y[t] + 0.25 y[t-1], history 4, 8: 0.5*8 + 0.25*4 = 5, then
  // 0.5*5 + 0.25*8 = 4.5.
  const std::vector<double> expected{5.0, 4.5};
  CHECK(forecast(R"(<TimeValue index="1" value="4"/><TimeValue index="2" value="8"/>)") == expected);
  CHECK(forecast(R"(<TimeValue index="2" value="8"/><TimeValue index="1" value="4"/>)") == expected);
  CHECK(forecast(R"(<TimeValue time="20.5" value="8"/><TimeValue time="3" value="4"/>)") == expected);
  CHECK(!loads(arima(R"(<TimeValue index="1" value="4"/><TimeValue value="8"/>)")));
  CHECK(!loads(arima(R"(<TimeValue index="1" value="4"/><TimeValue time="2" value="8"/>)")));
}

// ---- 4. invalid input values that end the record ----------------------------

static cpmml::Model load(const std::string& document) {
  const std::string path = write_document(document);
  cpmml::Model model(path, false);
  std::remove(path.c_str());
  return model;
}

static cpmml::Input row(const std::string& d, const std::string& i = "1", const std::string& b = "true") {
  cpmml::Input input;
  input["d"] = d;
  input["i"] = i;
  input["b"] = b;
  return input;
}

static void invalid_inputs() {
  // Absent attribute: the default treatment is returnInvalid.
  for (const std::string& attrs : {std::string(""), std::string(R"( invalidValueTreatment="returnInvalid")")}) {
    cpmml::Model model = load(regression(attrs));
    CHECK(model.evaluate(row("5")).as_double() == 20);
    CHECK(model.evaluate(row(" 5 ")).as_double() == 20);
    CHECK(model.evaluate(row("5", "+3")).as_double() == 40);
    CHECK(model.evaluate(row("INF")).as_double() == std::numeric_limits<double>::infinity());
    // D30: an input reads the same XSD 1.1 double grammar as the document,
    // so "+INF" is +INF (JPMML 1.7.7: Field "d" cannot accept invalid value
    // "+INF"); "+inf" is not in it, and an integer field takes no INF.
    CHECK(model.evaluate(row("+INF")).as_double() == std::numeric_limits<double>::infinity());
    // JPMML: Field "d" cannot accept invalid value "5abc" / "abc" / "1e" /
    // "0x10"; Field "i" cannot accept invalid value "3.5" / "INF";
    // Field "b" cannot accept invalid value "yes" / "2". The empty string is
    // in no lexical space but string's (P6.8, B37; JPMML alike), and "nan",
    // "-NaN", "+NaN" are not XSD's NaN (D11).
    for (const auto& input :
         {row("5abc"), row("abc"), row("+inf"), row("1e"), row("0x10"), row("5", "3.5"), row("5", "3abc"),
          row("5", "INF"), row("5", "+INF"), row("5", "1", "yes"), row("5", "1", "2"), row("5", "1", "-1"), row(""),
          row("   "), row("5", ""), row("5", "1", ""), row("nan"), row("-NaN"), row("+NaN"), row("5", "NaN")})
      CHECK(throws<cpmml::InvalidValueException>([&] { model.evaluate(input); }));
    // NaN is a value of double (P6.8, B39; XML Schema Part 2 §3.2.5), valid on
    // a field with no Interval or Values: 2 * NaN + 10 is NaN. JPMML 1.7.7:
    // Field "d" cannot accept invalid value NaN (D55).
    CHECK(std::isnan(model.evaluate(row("NaN")).as_double()));
    CHECK(std::isnan(model.evaluate(row(" NaN ")).as_double()));
    // Spec departures, each the XSD lexical space against JPMML's Java
    // parsing: JPMML scores these (i=3.0 as 3, i=1e2 as 100, b=TRUE as true,
    // d=1d as 1, d=inf as Infinity) and rejects b=" true ".
    for (const auto& input :
         {row("5", "3.0"), row("5", "1e2"), row("5", "1", "TRUE"), row("1d"), row("inf"), row("Infinity")})
      CHECK(throws<cpmml::InvalidValueException>([&] { model.evaluate(input); }));
    CHECK(model.evaluate(row("5", "1", " true ")).as_double() == 20);
    // validate() goes through the same reader.
    CHECK(throws<cpmml::InvalidValueException>([&] { model.validate(row("5abc")); }));
  }

  // asIs keeps a well-formed value -- NaN included -- but text that is not a
  // number has no value to keep. JPMML: NumberFormatException: For input
  // string: "5abc".
  {
    cpmml::Model model = load(regression(R"( invalidValueTreatment="asIs")"));
    CHECK(std::isnan(model.evaluate(row("NaN")).as_double()));
    CHECK(model.evaluate(row("+INF")).as_double() == std::numeric_limits<double>::infinity());  // D30
    for (const auto& input : {row("5abc"), row("abc"), row("+inf"), row("5", "3.5"), row("5", "1", "yes")})
      CHECK(throws<cpmml::InvalidValueException>([&] { model.evaluate(input); }));
  }
}

// The ParsingException a document's load throws, "" when it loads, or
// "OTHER: <what>" for any other exception (the base build threw
// std::out_of_range for an unresolved name).
static std::string load_error(const std::string& document) {
  const std::string path = write_document(document);
  std::string error;
  try {
    cpmml::Model model(path, false);
  } catch (const cpmml::ParsingException& e) {
    error = e.what();
    if (error.empty()) error = "?";
  } catch (const std::exception& e) {
    error = std::string("OTHER: ") + e.what();
  }
  std::remove(path.c_str());
  return error;
}

static bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

static std::string scoped(const std::string& dictionary, const std::string& td, const std::string& mining,
                          const std::string& output, const std::string& lt, const std::string& table) {
  return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" optype="continuous" dataType="double"/>)" +
         dictionary + "\n  </DataDictionary>" + td + R"(
  <RegressionModel modelName="m" functionName="regression">
    <MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/>)" +
         mining + "</MiningSchema>" + output + lt + "<RegressionTable intercept=\"1\">" + table +
         "</RegressionTable>\n  </RegressionModel>\n</PMML>";
}

static std::string lt_fields(const std::string& fields) {
  return "<LocalTransformations>" + fields + "</LocalTransformations>";
}

static std::string derived(const std::string& name, const std::string& expression) {
  return R"(<DerivedField name=")" + name + R"(" optype="continuous" dataType="double">)" + expression +
         "</DerivedField>";
}

static std::string field_ref(const std::string& name) { return R"(<FieldRef field=")" + name + R"("/>)"; }

static void names_and_scopes() {
  // Sanity: the plain document loads.
  CHECK(load_error(scoped("", "", "", "", "", R"(<NumericPredictor name="x" coefficient="2"/>)")).empty());

  // FieldScope.html: "DerivedFields in the TransformationDictionary that have
  // circular references ... are not valid PMML" (here in LocalTransformations,
  // which has no evaluation order either). The base build loaded it.
  const std::string cycle =
      load_error(scoped("", "", "", "", lt_fields(derived("a", field_ref("b")) + derived("b", field_ref("a"))), ""));
  CHECK(contains(cycle, "E-CYCLE") && contains(cycle, "circular reference"));
  // A name that resolves nowhere (§3.2 step 5): in a transformation (the base
  // build loaded it and the field was always missing) and in a model body (the
  // base build threw std::out_of_range "unordered_map::at: key not found").
  const std::string in_lt = load_error(scoped("", "", "", "", lt_fields(derived("a", field_ref("nope"))), ""));
  CHECK(contains(in_lt, "E-SCOPE-UNRESOLVED") && contains(in_lt, "\"nope\""));
  const std::string in_body =
      load_error(scoped("", "", "", "", "", R"(<NumericPredictor name="nope" coefficient="2"/>)"));
  CHECK(contains(in_body, "E-SCOPE-UNRESOLVED") && contains(in_body, "\"nope\"") &&
        contains(in_body, "RegressionModel \"m\""));
  // DataDictionary.html: "The name of a DataField must be unique".
  CHECK(
      contains(load_error(scoped(R"(<DataField name="x" optype="continuous" dataType="double"/>)", "", "", "", "", "")),
               "E-NAME-DUPLICATE"));
  // FieldScope.html: "For top-level Models, their MiningSchema can refer only
  // to DataFields in the DataDictionary".
  CHECK(contains(
      load_error(scoped("", "<TransformationDictionary>" + derived("t", field_ref("x")) + "</TransformationDictionary>",
                        R"(<MiningField name="t"/>)", "", "", "")),
      "E-SCOPE-TOP-LEVEL"));

  // Accepted with a warning: a forward reference (Q4, B12), a name equal to
  // a MiningField of the same model (decided 2026-11-18), a LocalTransformations
  // field named like a TransformationDictionary field (fix_derivedfield_shadow).
  CHECK(load_error(scoped("", "", "", "", lt_fields(derived("a", field_ref("b")) + derived("b", field_ref("x"))),
                          R"(<NumericPredictor name="a" coefficient="2"/>)"))
            .empty());
  CHECK(
      load_error(
          scoped(
              "", "", "",
              R"(<Output><OutputField name="y" optype="continuous" dataType="double" feature="predictedValue"/></Output>)",
              "", ""))
          .empty());
  CHECK(
      load_error(scoped("", "<TransformationDictionary>" + derived("t", field_ref("x")) + "</TransformationDictionary>",
                        "", "", lt_fields(derived("t", field_ref("y"))), ""))
          .empty());

  // Segment OutputFields across siblings. Two segments of `method`, the first
  // with OutputField `segment_output`; the second reads `o` in its MiningSchema
  // (chain) or its Segment predicate (otherwise); the MiningModel has OutputField
  // `parent_output`.
  const auto segments = [](const std::string& method, const std::string& parent_output,
                           const std::string& segment_output) {
    const bool chain = method == "modelChain";
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary><DataField name="i" optype="continuous" dataType="double"/>
    <DataField name="y" optype="continuous" dataType="double"/></DataDictionary>
  <MiningModel functionName="regression">
    <MiningSchema><MiningField name="i"/><MiningField name="y" usageType="target"/></MiningSchema>
    <Output><OutputField name=")" +
           parent_output + R"(" optype="continuous" dataType="double" feature="predictedValue"/></Output>
    <Segmentation multipleModelMethod=")" +
           method + R"(">
      <Segment id="1"><True/><RegressionModel functionName="regression">
        <MiningSchema><MiningField name="i"/></MiningSchema>
        <Output><OutputField name=")" +
           segment_output + R"(" optype="continuous" dataType="double" feature="predictedValue"/></Output>
        <RegressionTable intercept="1"><NumericPredictor name="i" coefficient="1"/></RegressionTable>
      </RegressionModel></Segment>
      <Segment id="2">)" +
           (chain ? std::string("<True/>")
                  : std::string(R"(<SimplePredicate field="o" operator="greaterThan" value="2"/>)")) +
           R"(<RegressionModel functionName="regression">
        <MiningSchema><MiningField name=")" +
           (chain ? "o" : "i") + R"("/></MiningSchema>
        <RegressionTable intercept="0"><NumericPredictor name=")" +
           (chain ? "o" : "i") + R"(" coefficient="2"/></RegressionTable>
      </RegressionModel></Segment>
    </Segmentation>
  </MiningModel>
</PMML>)";
  };
  // FieldScope.html: "In a model chain, all Outputs from the segment models
  // become part of the enclosing mining model scope."
  CHECK(load_error(segments("modelChain", "p", "o")).empty());
  // "Note that for model chaining, Outputs cannot be duplicated across segment
  // since they all belong to the same scope": one error, and the later
  // segment's MiningField "o" still resolves (no follow-on E-SCOPE-UNRESOLVED).
  const std::string chain_duplicate = load_error(segments("modelChain", "o", "o"));
  CHECK(contains(chain_duplicate, "has 1 error:") && contains(chain_duplicate, "E-NAME-DUPLICATE") &&
        !contains(chain_duplicate, "E-SCOPE-UNRESOLVED"));
  // "Outputs are generally local to a model, except when the model is used in
  // a model chain": outside a chain an earlier sibling's OutputField is not in
  // the parent's scope. JPMML 1.7.7 and the base build score this document
  // (JPMML evaluates the predicate lazily, after segment 1); a departure.
  CHECK(contains(load_error(segments("selectFirst", "p", "o")), "E-SCOPE-UNRESOLVED"));
  // Within a model chain, only the Outputs of the segments before a reference
  // are defined: FieldScope.html "All other fields in PMML must be defined
  // before they are referenced" (Q4/D12 accept forward references within one
  // container, not to a later segment's Output). Segment 1 reads segment 2's
  // OutputField "q" in its predicate and in its model body (an implicit
  // pass-through, Q3). JPMML 1.7.7: 'Field "q" is not defined'; the base build
  // threw std::out_of_range; a first P2.1 build loaded both and read q missing.
  const auto chain_forward = [](bool in_body) {
    return std::string(R"(<?xml version="1.0"?><PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary><DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="s" optype="categorical" dataType="string"/>
    <DataField name="y" optype="continuous" dataType="double"/></DataDictionary>
  <MiningModel functionName="regression">
    <MiningSchema><MiningField name="x"/><MiningField name="s"/><MiningField name="y" usageType="target"/></MiningSchema>
    <Segmentation multipleModelMethod="modelChain">
      <Segment id="1">)") +
           (in_body ? "<True/>" : R"(<SimplePredicate field="q" operator="greaterThan" value="1"/>)") +
           R"(<TreeModel functionName="regression" noTrueChildStrategy="returnLastPrediction">
        <MiningSchema><MiningField name="x"/><MiningField name="s"/></MiningSchema>
        <Output><OutputField name="p1" optype="continuous" dataType="double" feature="predictedValue"/></Output>
        <Node score="7"><True/>)" +
           (in_body ? R"(<Node score="8"><SimplePredicate field="q" operator="greaterThan" value="1"/></Node>)" : "") +
           R"(</Node>
      </TreeModel></Segment>
      <Segment id="2"><True/><TreeModel functionName="regression">
        <MiningSchema><MiningField name="x"/><MiningField name="s"/></MiningSchema>
        <Output><OutputField name="q" optype="continuous" dataType="double" feature="predictedValue"/></Output>
        <Node score="3"><True/></Node>
      </TreeModel></Segment>
    </Segmentation>
  </MiningModel>
</PMML>)";
  };
  for (const bool in_body : {false, true}) {
    const std::string forward = load_error(chain_forward(in_body));
    CHECK(contains(forward, "E-SCOPE-UNRESOLVED") && contains(forward, "\"q\""));
  }
  // The backward reference loads: segment 2's predicate reads segment 1's p1.
  std::string backward = chain_forward(true);
  const auto swap = [&backward](const std::string& from, const std::string& to) {
    const std::size_t at = backward.find(from);
    if (at != std::string::npos) backward.replace(at, from.size(), to);
    return at != std::string::npos;
  };
  CHECK(swap(R"(<Node score="8"><SimplePredicate field="q" operator="greaterThan" value="1"/></Node>)", "") &&
        swap(R"(<Segment id="2"><True/>)",
             R"(<Segment id="2"><SimplePredicate field="p1" operator="greaterThan" value="1"/>)"));
  CHECK(load_error(backward).empty());
  // A Segment's predicate is evaluated before its model: the segment's own
  // OutputField is not defined there (JPMML 1.7.7: 'Field "q" is not defined').
  std::string own = backward;
  own.replace(own.find(R"(field="p1")"), 10, R"(field="q")");
  const std::string own_error = load_error(own);
  CHECK(contains(own_error, "E-SCOPE-UNRESOLVED") && contains(own_error, "\"q\""));

  // B45: the record is invalid when any MiningField fails its valid values
  // (D25), and the error names that field, read by the model or not.
  cpmml::Model model =
      load(scoped(R"(<DataField name="z" optype="categorical" dataType="string"><Value value="a"/></DataField>)", "",
                  R"(<MiningField name="z"/>)", "", "", ""));
  cpmml::Input input;
  input["x"] = "1";
  input["z"] = "b";
  std::string message;
  try {
    model.evaluate(input);
  } catch (const cpmml::InvalidValueException& e) {
    message = e.what();
  }
  CHECK(contains(message, "Invalid value for field: z") && contains(message, "\"b\""));
}

// Document text (design commit P2.2, typed-core.md §3.4): every attribute is
// read with its XSD type, a value of a field by the K1 rule in the field's
// type, and a MapValues table's keys must be unique and not NaN.
static std::string typed_doc(const std::string& td, const std::string& table = "") {
  return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="s" optype="categorical" dataType="string"/>
    <DataField name="i" optype="continuous" dataType="integer"/>
    <DataField name="f" optype="continuous" dataType="float"/>
    <DataField name="d" optype="continuous" dataType="double"/>
    <DataField name="b" optype="categorical" dataType="boolean"/>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <TransformationDictionary>)" +
         td + R"(</TransformationDictionary>
  <RegressionModel functionName="regression">
    <MiningSchema><MiningField name="s"/><MiningField name="i"/><MiningField name="f"/><MiningField name="d"/>
      <MiningField name="b"/><MiningField name="y" usageType="target"/></MiningSchema>
    <RegressionTable intercept="0">)" +
         table + R"(</RegressionTable>
  </RegressionModel>
</PMML>)";
}

// A DerivedField x of `type` over a MapValues keyed by `field` with `rows`
// (key, output) and the MapValues attributes `attrs`.
static std::string map_values(const std::string& type, const std::string& field,
                              const std::vector<std::pair<std::string, std::string>>& rows,
                              const std::string& attrs = "") {
  std::string table;
  for (const auto& [k, v] : rows) table += "<row><k>" + k + "</k><v>" + v + "</v></row>";
  return R"(<DerivedField name="x" optype="continuous" dataType=")" + type + R"("><MapValues outputColumn="v")" +
         attrs + R"(><FieldColumnPair field=")" + field + R"(" column="k"/><InlineTable>)" + table +
         "</InlineTable></MapValues></DerivedField>";
}

static std::string set_tree(const std::string& field, const std::string& members) {
  return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="s" optype="categorical" dataType="string"/>
    <DataField name="d" optype="continuous" dataType="double"/>
    <DataField name="y" optype="categorical" dataType="string"/>
  </DataDictionary>
  <TreeModel functionName="classification">
    <MiningSchema><MiningField name="s"/><MiningField name="d"/><MiningField name="y" usageType="target"/></MiningSchema>
    <Node score="a"><True/><Node score="b"><SimpleSetPredicate field=")" +
         field + R"(" booleanOperator="isIn"><Array type="string">)" + members +
         R"(</Array></SimpleSetPredicate></Node></Node>
  </TreeModel>
</PMML>)";
}

static std::string grm_covariate(const std::string& value) {
  return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML version="4.4" xmlns="http://www.dmg.org/PMML-4_4"><Header/>
  <DataDictionary><DataField name="x1" optype="continuous" dataType="double"/>
    <DataField name="y" optype="continuous" dataType="double"/></DataDictionary>
  <GeneralRegressionModel modelType="regression" functionName="regression" targetVariableName="y">
    <MiningSchema><MiningField name="x1"/><MiningField name="y" usageType="target"/></MiningSchema>
    <ParameterList><Parameter name="p0"/><Parameter name="p1"/></ParameterList>
    <CovariateList><Predictor name="x1"/></CovariateList>
    <PPMatrix><PPCell value=")" +
         value + R"(" predictorName="x1" parameterName="p1"/></PPMatrix>
    <ParamMatrix><PCell parameterName="p0" beta="0.2"/><PCell parameterName="p1" beta="-0.5"/></ParamMatrix>
  </GeneralRegressionModel>
</PMML>)";
}

static void document_text() {
  // §2.7 / D26: "A NaN key is a load error (it can match nothing)". The
  // fuzzer case behind fix_mapvalues_nan_key (B35), as it was registered:
  // JPMML 1.7.7 loads it and the row never matches.
  const std::string nan_key = R"PMML(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/><DataDictionary><DataField name="s" optype="categorical" dataType="string"></DataField><DataField name="i" optype="continuous" dataType="integer"></DataField><DataField name="f" optype="continuous" dataType="float"></DataField><DataField name="d" optype="continuous" dataType="double"></DataField><DataField name="b" optype="categorical" dataType="boolean"></DataField><DataField name="y" optype="continuous" dataType="double"/></DataDictionary><TransformationDictionary><DerivedField name="x" optype="continuous" dataType="integer"><MapValues outputColumn="v"><FieldColumnPair field="d" column="k"/><InlineTable><row><k>NaN</k><v>3</v></row><row><k>-1.25</k><v>007</v></row><row><k>0.1</k><v>1</v></row></InlineTable></MapValues></DerivedField></TransformationDictionary><RegressionModel functionName="regression"><MiningSchema><MiningField name="s"/><MiningField name="i"/><MiningField name="f"/><MiningField name="d"/><MiningField name="b"/><MiningField name="y" usageType="target"/></MiningSchema><Output><OutputField name="o_s" optype="categorical" dataType="string" feature="transformedValue"><FieldRef field="x"/></OutputField><OutputField name="o_t" optype="continuous" dataType="integer" feature="transformedValue"><FieldRef field="x"/></OutputField></Output><RegressionTable intercept="0"><NumericPredictor name="x" coefficient="1"/></RegressionTable></RegressionModel></PMML>)PMML";
  CHECK(contains(load_error(nan_key), "E-KEY-NAN"));
  // A NaN key over an integer field is the xs:double NaN (§3.4 rule 2).
  CHECK(contains(load_error(typed_doc(map_values("double", "i", {{"NaN", "1"}, {"3", "2"}}))), "E-KEY-NAN"));
  CHECK(load_error(typed_doc(map_values("double", "s", {{"NaN", "1"}, {"3", "2"}}))).empty());  // a string
  // A SimpleSetPredicate member too, whatever the number of members (the
  // linear path must give the hashed path's answers, P1.2).
  CHECK(contains(load_error(set_tree("d", "1 NaN 3")), "E-KEY-NAN"));
  CHECK(load_error(set_tree("d", "1 2 3")).empty());
  CHECK(load_error(set_tree("s", "1 NaN 3")).empty());

  // B42, Transformations.html (MapValues): "it is an error if the table
  // entries used for matching are not unique". Keys are equal once typed:
  // an integer 3 and 3.0, a double 3.5 and 3.50, a float 0.1 and its double
  // spelling, 0 and -0 (§2.7 KeyEqual), boolean true and 1, the same
  // string. The base build loaded each, one row silently winning; JPMML
  // refuses each ("Element InlineTable is not valid").
  for (const auto& [field, a, b] : std::vector<std::tuple<std::string, std::string, std::string>>{
           {"i", "3", "3.0"},
           {"d", "3.5", "3.50"},
           {"f", "0.1", "0.10000000149011612"},
           {"d", "0", "-0"},
           {"b", "true", "1"},
           {"s", "a", "a"}}) {
    const std::string error = load_error(typed_doc(map_values("double", field, {{a, "1"}, {b, "2"}})));
    CHECK(contains(error, "E-KEY-DUPLICATE"));
  }
  CHECK(load_error(typed_doc(map_values("double", "s", {{"1", "1"}, {"1.0", "2"}}))).empty());  // two strings
  // Design item P6.62 (decision (27a)): the message is the binder's report's
  // (bind::OneRowPerKey, test/bind_report.cc p6.62-mapvalues-*): both rows
  // by position, both keys as written, the spec text.
  CHECK(contains(load_error(typed_doc(map_values("double", "i", {{"1", "1"}, {"3", "1"}, {"3.0", "2"}}))),
                 "E-KEY-DUPLICATE: MapValues: InlineTable rows 2 and 3 name key <k>3</k> twice (written <k>3</k> "
                 "and <k>3.0</k>) (Transformations.html: \"it is an error if the table entries used for matching are "
                 "not unique\"; one row per key once typed: B42)"));
  CHECK(contains(load_error(typed_doc(map_values("double", "s", {{"a", "1"}, {"a", "2"}}))),
                 "E-KEY-DUPLICATE: MapValues: InlineTable rows 1 and 2 name key <k>a</k> twice (Transformations.html"));
  CHECK(load_error(typed_doc(map_values("double", "d", {{"0.1", "1"}, {"0.10000000149011612", "2"}}))).empty());

  // MapValues and Discretize values are of their own dataType, else of the
  // nearest enclosing declared type (§3.4, D21), parsed strictly as it: an
  // integer's "1.5" is malformed (the base build read it in the engine's
  // double).
  CHECK(contains(load_error(typed_doc(map_values("double", "s", {{"a", "1.5"}}, R"( dataType="integer")"))),
                 "E-VALUE-MALFORMED"));
  CHECK(contains(load_error(typed_doc(map_values("integer", "s", {{"a", "1.5"}}))), "E-VALUE-MALFORMED"));
  CHECK(load_error(typed_doc(map_values("integer", "s", {{"a", "007"}}))).empty());
  CHECK(contains(load_error(typed_doc(map_values("double", "s", {{"a", "1"}}, R"( dataType="double" defaultValue="x")"))),
                 "E-VALUE-MALFORMED"));
  const std::string discretize =
      R"(<DerivedField name="x" optype="continuous" dataType="integer"><Discretize field="d"><DiscretizeBin binValue=")";
  const std::string bin = R"("><Interval closure="closedOpen" leftMargin="0" rightMargin="3"/></DiscretizeBin></Discretize></DerivedField>)";
  CHECK(contains(load_error(typed_doc(discretize + "1.50" + bin)), "E-VALUE-MALFORMED"));
  CHECK(load_error(typed_doc(discretize + "2" + bin)).empty());
  // A string MapValues in a double DerivedField is cast at load (§2.6); text
  // with no double value has no value to give.
  CHECK(load_error(typed_doc(map_values("double", "s", {{"a", "1.50"}}, R"( dataType="string")"))).empty());
  CHECK(contains(load_error(typed_doc(map_values("double", "s", {{"a", "abc"}}, R"( dataType="string")"))),
                 "E-VALUE-MALFORMED"));

  // Apply mapMissingTo/defaultValue are of the Apply's result type (§3.4):
  // "true" for equal in a double DerivedField (the base build refused it:
  // "true" is not a valid double), not "abc" for +. They are then cast to the
  // enclosing DerivedField's type at load (§2.6): concat's "5" is the double
  // 5, its "abc" has no double value.
  const auto apply = [](const std::string& type, const std::string& function, const std::string& attrs) {
    return R"(<DerivedField name="x" optype="continuous" dataType=")" + type + R"("><Apply function=")" + function +
           R"(" )" + attrs + R"(><FieldRef field="i"/><Constant>3</Constant></Apply></DerivedField>)";
  };
  CHECK(load_error(typed_doc(apply("double", "equal", R"(mapMissingTo="true")"))).empty());
  CHECK(load_error(typed_doc(apply("double", "concat", R"(mapMissingTo="5")"))).empty());
  CHECK(contains(load_error(typed_doc(apply("double", "concat", R"(mapMissingTo="abc")"))), "E-VALUE-MALFORMED"));
  CHECK(load_error(typed_doc(apply("string", "concat", R"(mapMissingTo="abc")"))).empty());
  // FieldRef@mapMissingTo is "parsed as T(field) by the rule above" (§3.4,
  // K1), then cast to the enclosing DerivedField's type: an integer field's
  // "2.5" is a double (rule 2); a double field's "abc" is malformed; a string
  // field's "5" is the double 5 in a double DerivedField, its "abc" has no
  // double value.
  const auto fieldref = [](const std::string& type, const std::string& field, const std::string& text) {
    return R"(<DerivedField name="x" optype="continuous" dataType=")" + type + R"("><FieldRef field=")" + field +
           R"(" mapMissingTo=")" + text + R"("/></DerivedField>)";
  };
  CHECK(load_error(typed_doc(fieldref("double", "i", "2.5"))).empty());
  CHECK(contains(load_error(typed_doc(fieldref("string", "d", "abc"))), "E-VALUE-MALFORMED"));
  CHECK(load_error(typed_doc(fieldref("double", "s", "5"))).empty());
  CHECK(contains(load_error(typed_doc(fieldref("double", "s", "abc"))), "E-VALUE-MALFORMED"));
  CHECK(contains(load_error(typed_doc(apply("string", "+", R"(mapMissingTo="abc")"))), "E-VALUE-MALFORMED"));
  CHECK(contains(load_error(typed_doc(apply("string", "+", R"(defaultValue="abc")"))), "E-VALUE-MALFORMED"));
  // NormContinuous and NormDiscrete mapMissingTo and LinearNorm orig/norm are
  // NUMBER (xs:double) in a string DerivedField too (B11): the base build read
  // them as strings, so these loaded and interpolated string codes.
  const std::string nc = R"(<DerivedField name="x" optype="categorical" dataType="string"><NormContinuous field="d")";
  CHECK(load_error(typed_doc(nc + R"(><LinearNorm orig="0" norm="0"/><LinearNorm orig="1" norm="1"/></NormContinuous></DerivedField>)"))
            .empty());
  CHECK(!load_error(typed_doc(nc + R"(><LinearNorm orig="a" norm="0"/><LinearNorm orig="b" norm="1"/></NormContinuous></DerivedField>)"))
             .empty());
  CHECK(!load_error(typed_doc(nc + R"( mapMissingTo="m"><LinearNorm orig="0" norm="0"/><LinearNorm orig="1" norm="1"/></NormContinuous></DerivedField>)"))
             .empty());
  CHECK(!load_error(typed_doc(R"(<DerivedField name="x" optype="categorical" dataType="string"><NormDiscrete field="s" value="a" mapMissingTo="m"/></DerivedField>)"))
             .empty());

  // B7, pmml-4-4.xsd: <xs:attribute name="exponent" type="INT-NUMBER"
  // default="1"/>; INT-NUMBER is xs:integer. The base build read "2.5" as a
  // double (4^2.5 = 32); JPMML 1.7.7 loads it and scores x^1.
  const auto exponent = [](const std::string& e) {
    return typed_doc("", R"(<NumericPredictor name="i" coefficient="1" exponent=")" + e + R"("/>)");
  };
  // D28 (decided 2026-11-18): "2.0", "2e0", "2.5" are not in the xs:integer
  // lexical space ("a finite-length sequence of decimal digits (#x30-#x39)
  // with an optional leading sign", XML Schema Part 2 §3.3.13.1) and are load
  // errors; "+2", "02" and " 2 " (whiteSpace collapse) are the integer 2
  // (fixture fix_numericpredictor_exponent_text scores them).
  CHECK(!load_error(exponent("2.5")).empty());
  CHECK(!load_error(exponent("2.0")).empty());
  CHECK(!load_error(exponent("2e0")).empty());
  CHECK(load_error(exponent("2")).empty());
  CHECK(load_error(exponent("-1")).empty());
  CHECK(load_error(exponent("+2")).empty());
  CHECK(load_error(exponent("02")).empty());
  CHECK(load_error(exponent(" 2 ")).empty());
  // D29 (decided 2026-11-18): NormDiscrete@value is read in its field's type
  // by K1 (§3.4): on an integer field "3.5" is the double 3.5 (rule 2) and
  // loads (JPMML 1.7.7 refuses it, NumberFormatException; fixture
  // fix_normdiscrete_integer_decimal scores it 0); non-numeric text on a
  // numeric field is rule 3, a load error.
  const auto norm_discrete = [](const std::string& field, const std::string& value) {
    return typed_doc(R"(<DerivedField name="x" optype="continuous" dataType="double"><NormDiscrete field=")" + field +
                     R"(" value=")" + value + R"("/></DerivedField>)");
  };
  CHECK(load_error(norm_discrete("i", "3.5")).empty());
  CHECK(load_error(norm_discrete("i", "3.0")).empty());
  CHECK(!load_error(norm_discrete("i", "abc")).empty());
  CHECK(!load_error(norm_discrete("d", "abc")).empty());
  CHECK(!load_error(norm_discrete("b", "yes")).empty());
  CHECK(load_error(norm_discrete("s", "abc")).empty());
  // A GeneralRegression covariate's PPCell@value is its exponent
  // (GeneralRegression.html: "the cell value is set to the exponent"), and
  // D28 (§8.5) reads it as INT-NUMBER, xs:integer, as NumericPredictor's:
  // malformed or non-integer text is a load error (the base build failed
  // every record for "two" and scored x^2.5 for "2.5").
  CHECK(load_error(grm_covariate("2")).empty());
  CHECK(load_error(grm_covariate("+2")).empty());
  CHECK(load_error(grm_covariate("02")).empty());
  CHECK(load_error(grm_covariate(" 2 ")).empty());
  CHECK(contains(load_error(grm_covariate("two")), "E-ATTRIBUTE-MALFORMED"));
  CHECK(contains(load_error(grm_covariate("2.5")), "E-ATTRIBUTE-MALFORMED"));
  CHECK(contains(load_error(grm_covariate("2.0")), "E-ATTRIBUTE-MALFORMED"));
  CHECK(contains(load_error(grm_covariate("2e0")), "E-ATTRIBUTE-MALFORMED"));
  // D29 is fixture fix_normdiscrete_integer_decimal (value="3.5" on an
  // integer field loads and gives 0) and the norm_discrete checks above.
}

// Constant typing (typed-core P2.3, §3.4; expression/constant.h): the load
// errors a fixture cannot hold. Each document is one TransformationDictionary
// DerivedField over the Constant (an OutputField would catch the error until
// P2.5, B13). JPMML 1.7.7 was probed on each and is noted where it departs.
static std::string constant_field(const std::string& type, const std::string& expression) {
  return typed_doc(R"(<DerivedField name="x" optype="continuous" dataType=")" + type + R"(">)" + expression +
                   "</DerivedField>");
}

static void constants() {
  const auto error = [](const std::string& type, const std::string& expression) {
    return load_error(constant_field(type, expression));
  };
  const auto malformed = [&](const std::string& type, const std::string& expression) {
    return contains(error(type, expression), "E-VALUE-MALFORMED");
  };
  // dataType given ("The dataType of Constant can be optionally specified"):
  // the text is read in that type, XSD-strict. The
  // base build read integer text as a double (1.5 loaded). JPMML 1.7.7
  // refuses the first four too (NumberFormatException) but scores
  // dataType="boolean" TRUE as true (Java's parseBoolean) and
  // dataType="integer" 1e3 as 1000: departures, the spec deciding (XML Schema
  // Part 2 §3.2.2.1, boolean: "{true, false, 1, 0}"; §3.3.13.1, integer: "a
  // finite-length sequence of decimal digits (#x30-#x39) with an optional
  // leading sign").
  CHECK(malformed("double", R"(<Constant dataType="integer">1.5</Constant>)"));
  CHECK(malformed("double", R"(<Constant dataType="integer">INF</Constant>)"));  // only float, double (S3)
  CHECK(malformed("double", R"(<Constant dataType="double">Infinity</Constant>)"));
  CHECK(malformed("double", R"(<Constant dataType="double">1d</Constant>)"));
  CHECK(malformed("boolean", R"(<Constant dataType="boolean">TRUE</Constant>)"));
  CHECK(malformed("double", R"(<Constant dataType="integer">1e3</Constant>)"));
  CHECK(contains(error("double", R"(<Constant dataType="real">1</Constant>)"), "E-ENUM"));
  // S3: NaN, INF, -INF "are case insensitive and only meaningful as floating
  // point values"; the base build refused inf.
  CHECK(error("double", R"(<Constant dataType="double">inF</Constant>)").empty());
  CHECK(error("double", R"(<Constant dataType="float">-iNf</Constant>)").empty());
  CHECK(error("double", R"(<Constant dataType="double">nan</Constant>)").empty());
  // D30: +INF is INF's XSD 1.1 spelling (the Constant text links
  // xmlschema11-2 #float), case-insensitive as INF is. JPMML 1.7.7 refuses
  // each (NumberFormatException: For input string: "+INF"). +NaN is not a
  // literal, and an integer takes no INF.
  CHECK(error("double", R"(<Constant dataType="double">+INF</Constant>)").empty());
  CHECK(error("double", R"(<Constant dataType="double">+inf</Constant>)").empty());
  CHECK(error("double", R"(<Constant dataType="float">+Inf</Constant>)").empty());
  CHECK(malformed("double", R"(<Constant dataType="double">+NaN</Constant>)"));
  CHECK(malformed("double", R"(<Constant dataType="double">+Infinity</Constant>)"));
  CHECK(malformed("double", R"(<Constant dataType="integer">+INF</Constant>)"));
  // Empty content of a typed number is a missing value, blanks-only content
  // is not empty (xs:string, whiteSpace preserve) and collapses to "", which
  // no number reads (P1.2; JPMML: "empty String"). The engine's pugixml flags
  // drop a blanks-only text, so this is read from the document text.
  CHECK(error("double", R"(<Constant dataType="double"></Constant>)").empty());
  CHECK(error("double", R"(<Constant dataType="double"/>)").empty());
  CHECK(error("double", R"(<Constant dataType="double"><!-- none --></Constant>)").empty());
  CHECK(malformed("double", R"(<Constant dataType="double"> </Constant>)"));
  CHECK(malformed("double", "<Constant dataType=\"double\">\n\t</Constant>"));
  CHECK(malformed("double", R"(<Constant dataType="double"> <!-- none --> </Constant>)"));
  CHECK(malformed("double", R"(<Constant dataType="double" note="a>b"> </Constant>)"));  // '>' in an attribute
  CHECK(error("double", R"(<Constant dataType="double"> 1 </Constant>)").empty());
  // "If the missing attribute is true, the constant will be taken as a
  // missing value, regardless of the content."
  CHECK(error("double", R"(<Constant dataType="integer" missing="true">abc</Constant>)").empty());
  CHECK(error("double", R"(<Constant missing="true">99999999999999999999</Constant>)").empty());
  CHECK(contains(error("double", R"(<Constant dataType="double" missing="yes">1</Constant>)"), "missing"));
  // No dataType: an integer beyond int64 is a load error (§3.4, D4; JPMML
  // reads it as a string and refuses "+": "No PMML data type for the
  // intersection of PMML data types double and string").
  CHECK(malformed("double",
                  R"(<Apply function="+"><FieldRef field="d"/><Constant>99999999999999999999</Constant></Apply>)"));
  CHECK(error("double", R"(<Apply function="+"><FieldRef field="d"/><Constant>9223372036854775807</Constant></Apply>)")
            .empty());
  // S2: an untyped Constant argument inherits the parameter's dataType, so it
  // must be a value of it. substring's startPos is declared integer
  // (JPMML 1.7.7 loads 1.0 and scores it as 1: a departure, the spec's
  // "inherit the dataType" decides); the condition of if and the argument of
  // not are boolean (JPMML: IllegalArgumentException "yes" at the first
  // record).
  CHECK(malformed(
      "string",
      R"(<Apply function="substring"><FieldRef field="s"/><Constant>1.0</Constant><Constant>2</Constant></Apply>)"));
  CHECK(
      error("string",
            R"(<Apply function="substring"><FieldRef field="s"/><Constant>1</Constant><Constant>2</Constant></Apply>)")
          .empty());
  CHECK(malformed(
      "integer",
      R"(<Apply function="if"><Constant>yes</Constant><Constant>1</Constant><Constant>2</Constant></Apply>)"));
  CHECK(malformed("boolean", R"(<Apply function="not"><Constant>2</Constant></Apply>)"));
  // The blanks of a Constant are its text as XML hands it on, whatever the
  // document's encoding: XML 1.0 §2.11, "translating both the two-character
  // sequence #xD #xA and any #xD that is not followed by #xA to a single
  // #xA", so stringLength of CR LF is 1 (JPMML 1.7.7 agrees); a document
  // pugixml converts from ISO-8859-1 reads them as a UTF-8 one does (the
  // first P2.3 draft failed to load it once a non-ASCII byte preceded the
  // Constant).
  const auto length_of = [](const std::string& document) {
    const std::string path = write_document(document);
    double length = -1;
    try {
      cpmml::Model model(path, false);
      length = model.evaluate(row("1")).as_double();
    } catch (const std::exception&) {
    }
    std::remove(path.c_str());
    return length;
  };
  const auto blanks_doc = [](const std::string& blanks) {
    return typed_doc(R"(<DerivedField name="x" optype="continuous" dataType="integer">)"
                     R"(<Apply function="stringLength"><Constant>)" +
                         blanks + "</Constant></Apply></DerivedField>",
                     R"(<NumericPredictor name="x" coefficient="1"/>)");
  };
  const auto latin1 = [](std::string document) {
    document.replace(document.find("UTF-8"), 5, "ISO-8859-1");
    document.replace(document.find("<Header/>"), 9, "<Header description=\"caf\xE9\"/>");
    return document;
  };
  // The value of a Constant as the model's prediction (x times 1, d = 1).
  const auto value_of = [&](const std::string& expression) {
    return length_of(typed_doc(R"(<DerivedField name="x" optype="continuous" dataType="double">)" + expression +
                                   "</DerivedField>",
                               R"(<NumericPredictor name="x" coefficient="1"/>)"));
  };
  const double inf = std::numeric_limits<double>::infinity();
  CHECK(value_of(R"(<Constant dataType="double">+iNF</Constant>)") == inf);
  CHECK(value_of(R"(<Constant dataType="float">+INF</Constant>)") == inf);
  // An untyped +INF is a string (D10, D30): "non-numeric characters ... will
  // result in the Constant being treated as a string" (JPMML agrees).
  CHECK(value_of(R"(<Apply function="stringLength"><Constant>+INF</Constant></Apply>)") == 4);
  // D31: an untyped 1E400 is scientific notation, so a double ("A scientific
  // notation expression like 3.14e+5 or like 3.14E-5 should also be treated
  // as a double"), and beyond the double range it rounds to Infinity (XSD
  // 1.1). JPMML 1.7.7 reads it as a string: "No PMML data type for the
  // intersection of PMML data types double and string".
  CHECK(value_of(R"(<Apply function="+"><FieldRef field="d"/><Constant>1E400</Constant></Apply>)") == inf);
  CHECK(value_of(R"(<Apply function="+"><FieldRef field="d"/><Constant>-1e400</Constant></Apply>)") == -inf);
  CHECK(length_of(blanks_doc("\r\n")) == 1);
  CHECK(length_of(blanks_doc("\r")) == 1);
  CHECK(length_of(blanks_doc(" \r\n ")) == 3);
  CHECK(length_of(latin1(blanks_doc("  "))) == 2);
  CHECK(length_of(latin1(blanks_doc(""))) == 0);
  CHECK(contains(load_error(latin1(constant_field("double", R"(<Constant dataType="double"> </Constant>)"))),
                 "E-VALUE-MALFORMED"));
  CHECK(load_error(latin1(constant_field("double", R"(<Constant dataType="double"/>)"))).empty());
  // Parameters with no declared dataType inherit nothing: if's values and
  // concat's arguments are inferred, so "yes" is a string there.
  CHECK(error("string", R"(<Apply function="if"><Constant>true</Constant><Constant>yes</Constant></Apply>)").empty());
  CHECK(
      error("string", R"(<Apply function="concat"><Constant>yes</Constant><Constant>1.0</Constant></Apply>)").empty());
}

// A RegressionModel over typed_doc's fields whose Output holds the predicted
// value and `fields`.
static std::string output_doc(const std::string& fields, const std::string& td = "") {
  return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="s" optype="categorical" dataType="string"/>
    <DataField name="i" optype="continuous" dataType="integer"/>
    <DataField name="d" optype="continuous" dataType="double"/>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <TransformationDictionary>)" +
         td + R"(</TransformationDictionary>
  <RegressionModel functionName="regression">
    <MiningSchema><MiningField name="s"/><MiningField name="i"/><MiningField name="d"/>
      <MiningField name="y" usageType="target"/></MiningSchema>
    <Output>
      <OutputField name="p" optype="continuous" dataType="double" feature="predictedValue"/>
      )" + fields +
         R"(
    </Output>
    <RegressionTable intercept="0"><NumericPredictor name="d" coefficient="1"/></RegressionTable>
  </RegressionModel>
</PMML>)";
}

// An OutputField o of `type` with feature transformedValue over `expression`.
static std::string transformed(const std::string& type, const std::string& expression,
                               const std::string& attrs = "") {
  return R"(<OutputField name="o" optype="continuous" dataType=")" + type + R"(" feature="transformedValue")" +
         attrs + ">" + expression + "</OutputField>";
}

// Design commit P2.5 (no silent fallbacks; §3.6: "Nothing is caught and
// turned into a silent default"). B13: an OutputField whose expression fails
// to load fails the load, as the same expression does in a DerivedField; the
// base build caught the ParsingException and left the field empty on every
// record. B25: an Apply's Extension children are not arguments (pmml-4-4.xsd
// Apply: Extension*, then EXPRESSION*); the base build refused them.
static void no_silent_fallbacks() {
  const auto output_error = [](const std::string& type, const std::string& expression) {
    return load_error(output_doc(transformed(type, expression)));
  };
  // Control: a valid transformedValue loads.
  CHECK(output_error("double", R"(<Apply function="+"><FieldRef field="d"/><Constant>1</Constant></Apply>)").empty());
  // B13. Each loads on the base build, the field empty. JPMML 1.7.7 refuses
  // each at its first evaluation (lazy): 'Function "noSuchFunction" is not
  // defined', NumberFormatException 'For input string: "abc"',
  // NumberFormatException, TypeCheckException (Aggregate).
  CHECK(contains(output_error("double", R"(<Apply function="noSuchFunction"><FieldRef field="d"/></Apply>)"),
                 "noSuchFunction"));
  // §3.4 NormDiscrete: "non-numeric text on a numeric field -> load error"
  // (P2.2's error, which the catch hid inside an OutputField).
  CHECK(contains(output_error("double", R"(<NormDiscrete field="d" value="abc"/>)"), "abc"));
  CHECK(contains(output_error("double", R"(<Constant dataType="integer">1.5</Constant>)"), "E-VALUE-MALFORMED"));
  CHECK(contains(output_error("double", R"(<Aggregate field="d" function="sum"/>)"), "Aggregate"));
  CHECK(contains(output_error("integer", R"(<MapValues outputColumn="o" dataType="integer">
        <FieldColumnPair field="i" column="k"/>
        <InlineTable><row><k>3</k><o>1</o></row><row><k>3.0</k><o>2</o></row></InlineTable></MapValues>)"),
                 "E-KEY-DUPLICATE"));
  // An inner expression of the OutputField's Apply fails the same way.
  CHECK(!output_error("double", R"(<Apply function="+"><FieldRef field="d"/>
        <Apply function="noSuchFunction"><FieldRef field="d"/></Apply></Apply>)")
             .empty());
  // Output.html: "For this result feature, OutputField must contain an
  // EXPRESSION, unless it is used to refer to a transformed value of a
  // segment model through the segmentID attribute." The base build loaded
  // both, the first empty on every record and the second a copy of the field
  // its `value` names (not defined by the spec: "The attribute value is used
  // in conjunction with result features referring to specific values").
  // JPMML 1.7.7: "Required element OutputField/<Expression> is not defined".
  CHECK(contains(load_error(output_doc(transformed("double", ""))), "must contain an EXPRESSION"));
  CHECK(contains(load_error(output_doc(transformed("double", "", R"( value="d")"))), "must contain an EXPRESSION"));
  CHECK(contains(load_error(output_doc(transformed("double", R"(<Extension name="e"/>)"))),
                 "must contain an EXPRESSION"));
  // segmentId is not supported (B34, P8.15).
  CHECK(contains(load_error(output_doc(transformed("double", "", R"( segmentId="1")"))), "segmentId"));

  // B25. JPMML 1.7.7 loads and scores each (fixture fix_apply_extension).
  const std::string ext = R"(<Extension extender="X" name="n" value="v"><X-Thing a="1"/></Extension>)";
  CHECK(load_error(output_doc("", R"(<DerivedField name="x" optype="continuous" dataType="double"><Apply function="+">)" +
                                      ext + R"(<FieldRef field="d"/><Constant>1</Constant></Apply></DerivedField>)"))
            .empty());
  CHECK(output_error("double", R"(<Apply function="+">)" + ext + ext +
                                   R"(<FieldRef field="d"/><Constant>1</Constant></Apply>)")
            .empty());
  // The Extension is not counted: an untyped Constant after it is at position
  // 0, if's boolean condition (S2), so TRUE there is not a boolean and true
  // is.
  CHECK(contains(output_error("double", R"(<Apply function="if">)" + ext +
                                            R"(<Constant>TRUE</Constant><Constant>1</Constant></Apply>)"),
                 "E-VALUE-MALFORMED"));
  CHECK(output_error("double", R"(<Apply function="if">)" + ext +
                                   R"(<Constant>true</Constant><Constant>1</Constant></Apply>)")
            .empty());
  // Out of the XSD's order (an Extension between arguments) it is skipped as
  // well, as the argument count and the S2 positions already skip it; JPMML
  // 1.7.7 scores it so.
  CHECK(output_error("double", R"(<Apply function="+"><FieldRef field="d"/>)" + ext +
                                   R"(<Constant>1</Constant></Apply>)")
            .empty());
}

// Design commit P2.7 (§2.7, review S5): ordering a string against a number,
// in either order, is a load error, E-TYPE-ORDER-MIXED. DataDictionary.html:
// "Categorical field values can only be tested for equality, while ordinal
// field values in addition have an order defined"; an ordinal string is
// ordered by its Value sequence, an order of strings, and the least
// restrictive type of a string and a number is string (Functions.html:
// "string double float integer"), whose text order is no order of numbers.
// §2.7 makes no carve-out for a number whose text is a declared Value.
// Each document loads on the base build (af0485b), which compares the
// string's code with the number. JPMML 1.7.7 refuses most at evaluation
// (lazily): "Categorical value cannot be used in comparison operations" for a
// categorical string field on the left, NumberFormatException for a number on
// the left or a non-numeric string Constant on the right of a number field,
// 'Values "10" and "4" cannot be ordered' for an ordinal string field against
// a number that is not one of its Values. Departures, the spec deciding: it
// orders a continuous string field against a number as text, an ordinal
// string field against a number that is one of its Values by the Value
// sequence, and a number field against a numeric-text string Constant as
// numbers.
static void ordering() {
  const auto output_error = [](const std::string& expression, const std::string& td = "") {
    return load_error(output_doc(transformed("boolean", expression), td));
  };
  const std::string mixed = "E-TYPE-ORDER-MIXED";
  // Every ordering built-in (typing.h is_ordering), either order. An untyped Constant "solely
  // of numbers" is an integer (Transformations.html).
  for (const std::string f : {"lessThan", "lessOrEqual", "greaterThan", "greaterOrEqual"}) {
    CHECK(contains(output_error("<Apply function=\"" + f + "\"><FieldRef field=\"s\"/><Constant>10</Constant></Apply>"),
                   mixed));
    CHECK(contains(output_error("<Apply function=\"" + f + "\"><Constant>10</Constant><FieldRef field=\"s\"/></Apply>"),
                   mixed));
  }
  // The message names the function and the types, as the binder's does.
  CHECK(contains(output_error(R"(<Apply function="lessThan"><FieldRef field="s"/><FieldRef field="i"/></Apply>)"),
                 "E-TYPE-ORDER-MIXED: Apply \"lessThan\" in "));
  CHECK(contains(output_error(R"(<Apply function="lessThan"><FieldRef field="s"/><FieldRef field="i"/></Apply>)"),
                 "orders string against integer"));
  CHECK(contains(output_error(R"(<Apply function="greaterThan"><FieldRef field="d"/><FieldRef field="s"/></Apply>)"),
                 "orders double against string"));
  // A string Constant, typed or inferred, against a number field.
  CHECK(contains(output_error(R"(<Apply function="lessOrEqual"><FieldRef field="d"/><Constant dataType="string">abc</Constant></Apply>)"),
                 mixed));
  CHECK(contains(output_error(R"(<Apply function="lessOrEqual"><FieldRef field="i"/><Constant>abc</Constant></Apply>)"),
                 mixed));
  CHECK(contains(output_error(R"(<Apply function="lessThan"><FieldRef field="s"/><Constant dataType="float">2.5</Constant></Apply>)"),
                 "orders string against float"));
  // A numeric-text string Constant on the right of a number field (JPMML
  // 1.7.7 orders it as a number: i = 3, 20, 1 give true, false, true).
  CHECK(contains(output_error(R"(<Apply function="lessThan"><FieldRef field="i"/><Constant dataType="string">10</Constant></Apply>)"),
                 "orders integer against string"));
  // A number-typed expression (a numeric Apply) and a string-typed one.
  CHECK(contains(output_error(R"(<Apply function="lessThan"><Apply function="uppercase"><FieldRef field="s"/></Apply>
        <Apply function="+"><FieldRef field="i"/><Constant>1</Constant></Apply></Apply>)"),
                 mixed));
  // A continuous string DerivedField: the optype gives no order to text
  // against a number (JPMML 1.7.7 orders the texts).
  const std::string sc =
      R"(<DerivedField name="sc" optype="continuous" dataType="string"><FieldRef field="s"/></DerivedField>)";
  CHECK(contains(output_error(R"(<Apply function="greaterThan"><FieldRef field="sc"/><FieldRef field="d"/></Apply>)", sc),
                 mixed));
  // An ordinal string field with Values against a number whose text is one
  // of them (JPMML 1.7.7 orders it by the Value sequence: so = 1, 10, 2 give
  // true, false, false); §2.7 has no carve-out.
  CHECK(contains(load_error(R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="so" optype="ordinal" dataType="string"><Value value="1"/><Value value="2"/><Value value="10"/></DataField>
    <DataField name="d" optype="continuous" dataType="double"/>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <TransformationDictionary>
    <DerivedField name="t" optype="categorical" dataType="boolean"><Apply function="lessThan"><FieldRef field="so"/><Constant>2</Constant></Apply></DerivedField>
  </TransformationDictionary>
  <RegressionModel functionName="regression">
    <MiningSchema><MiningField name="so"/><MiningField name="d"/><MiningField name="y" usageType="target"/></MiningSchema>
    <Output>
      <OutputField name="p" optype="continuous" dataType="double" feature="predictedValue"/>
      <OutputField name="o" optype="categorical" dataType="boolean" feature="transformedValue"><FieldRef field="t"/></OutputField>
    </Output>
    <RegressionTable intercept="0"><NumericPredictor name="d" coefficient="1"/></RegressionTable>
  </RegressionModel>
</PMML>)"),
                 "orders string against integer"));
  // In a DerivedField, nested in if, and in an OutputField's inner Apply.
  CHECK(contains(load_error(output_doc("", R"(<DerivedField name="t" optype="categorical" dataType="boolean">
        <Apply function="greaterOrEqual"><FieldRef field="i"/><FieldRef field="s"/></Apply></DerivedField>)")),
                 mixed));
  CHECK(contains(output_error(R"(<Apply function="if"><Apply function="lessThan"><FieldRef field="s"/><Constant>3</Constant></Apply>
        <Constant dataType="boolean">true</Constant><Constant dataType="boolean">false</Constant></Apply>)"),
                 mixed));
  // Controls that load. Equality of a string and a number (§2.7 D2: the
  // number as text), either order.
  CHECK(output_error(R"(<Apply function="equal"><FieldRef field="s"/><Constant>10</Constant></Apply>)").empty());
  CHECK(output_error(R"(<Apply function="notEqual"><Constant>3</Constant><FieldRef field="s"/></Apply>)").empty());
  // string x string ordering, by code units (D19); of the continuous string
  // sc, since the categorical s is not ordered (P6.22, E-CATEGORICAL-ORDERING).
  CHECK(output_error(R"(<Apply function="lessThan"><FieldRef field="sc"/><Constant dataType="string">10</Constant></Apply>)",
                     sc)
            .empty());
  CHECK(output_error(R"(<Apply function="lessThan"><FieldRef field="sc"/><Apply function="uppercase"><FieldRef field="s"/></Apply></Apply>)",
                     sc)
            .empty());
  CHECK(contains(
      output_error(R"(<Apply function="lessThan"><FieldRef field="s"/><Constant dataType="string">10</Constant></Apply>)"),
      "E-CATEGORICAL-ORDERING: Apply \"lessThan\" in RegressionModel: categorical field \"s\" cannot be ordered"));
  // number x number in the promoted type (§2.5, D1).
  CHECK(output_error(R"(<Apply function="lessThan"><FieldRef field="i"/><FieldRef field="d"/></Apply>)").empty());
  CHECK(output_error(R"(<Apply function="greaterOrEqual"><Constant>10</Constant><FieldRef field="d"/></Apply>)").empty());
}

// Design commit P2.8b2 (§4.2): a built-in Apply with the wrong number of
// arguments is a load error, E-ARITY, naming the function. The arities are
// BuiltinFunctions.html's pseudo-declarations, written out here rather than
// read from the function table, so that a wrong row fails: "+" has
// <ParameterField name="a"/> and <ParameterField name="b"/>, "The functions
// -, *, and / are defined in the same way and have two parameters"; min, max,
// sum, avg, median and product take "a variable number of <FieldRef/>"
// (one or more, the table's reading); log10 "<ParameterField name="x"/>", "ln
// ..., sqrt ..., abs ..., exp ... are defined in the same way"; pow(x,y),
// threshold(x,y), modulo(x,y); floor "<ParameterField name="x"/>", ceil and
// round alike; isMissing and isNotMissing "<ParameterField name="input"/>";
// lessThan "<ParameterField name="x"/> <ParameterField name="y"/>" (equal,
// notEqual, lessOrEqual, greaterThan, greaterOrEqual "Result is dependent on
// applying either function to two input parameters"); not "<ParameterField
// name="x" dataType="boolean"/>"; isIn "<ParameterField name="x"/> The list
// takes a variable number of fields"; if "<ParameterField name="x"/>
// <ParameterField name="A"/> THEN part is required <ParameterField
// name="B"/> ELSE part is optional"; uppercase, lowercase, stringLength,
// trimBlanks one "input"; substring input, startPos, length; concat "two or
// more parameters"; replace input, pattern, replacement; matches input,
// pattern; normalCDF x, mu, sigma, "normalPDF(x, M, S)"; stdNormalCDF x,
// "stdNormalPDF(x)", erf "defined similar to stdNormalCDF"; expm1, ln1p, rint
// and the trigonometric functions x; hypot x, y. Each document loads on the
// base build (dd367e7), which checked the count on every record: every
// record failed ("evaluating apply function"), or was missing under
// invalidValueTreatment="asMissing", and concat with one argument and if with
// four scored. JPMML 1.7.7 refuses each at its first evaluation,
// InvalidArgumentListException 'Function "+" expects 2 values, got 1 values',
// except min with no argument, which it scores as missing (departure: the
// table's one or more).
static void arity() {
  struct Arity {
    const char* name;
    int min, max;  // max -1: variadic
  };
  static const Arity kSpec[] = {
      {"+", 2, 2},
      {"-", 2, 2},
      {"*", 2, 2},
      {"/", 2, 2},
      {"min", 1, -1},
      {"max", 1, -1},
      {"sum", 1, -1},
      {"avg", 1, -1},
      {"median", 1, -1},
      {"product", 1, -1},
      {"log10", 1, 1},
      {"ln", 1, 1},
      {"sqrt", 1, 1},
      {"abs", 1, 1},
      {"exp", 1, 1},
      {"pow", 2, 2},
      {"threshold", 2, 2},
      {"floor", 1, 1},
      {"ceil", 1, 1},
      {"round", 1, 1},
      {"modulo", 2, 2},
      {"isMissing", 1, 1},
      {"isNotMissing", 1, 1},
      {"equal", 2, 2},
      {"notEqual", 2, 2},
      {"lessThan", 2, 2},
      {"lessOrEqual", 2, 2},
      {"greaterThan", 2, 2},
      {"greaterOrEqual", 2, 2},
      {"not", 1, 1},
      {"and", 2, -1},
      {"or", 2, -1},
      {"isIn", 2, -1},
      {"isNotIn", 2, -1},
      {"if", 2, 3},
      {"uppercase", 1, 1},
      {"lowercase", 1, 1},
      {"stringLength", 1, 1},
      {"substring", 3, 3},
      {"trimBlanks", 1, 1},
      {"concat", 2, -1},
      {"replace", 3, 3},
      {"matches", 2, 2},
      {"normalCDF", 3, 3},
      {"normalPDF", 3, 3},
      {"stdNormalCDF", 1, 1},
      {"stdNormalPDF", 1, 1},
      {"erf", 1, 1},
      {"expm1", 1, 1},
      {"hypot", 2, 2},
      {"ln1p", 1, 1},
      {"rint", 1, 1},
      {"sin", 1, 1},
      {"asin", 1, 1},
      {"sinh", 1, 1},
      {"cos", 1, 1},
      {"acos", 1, 1},
      {"cosh", 1, 1},
      {"tan", 1, 1},
      {"atan", 1, 1},
      {"tanh", 1, 1},
      {"formatNumber", 2, 2},  // design item P4.9: input, pattern
  };
  const auto apply = [](const std::string& function, int n, const std::string& attrs = "") {
    std::string e = "<Apply function=\"" + function + "\"" + attrs + ">";
    for (int k = 0; k < n; k++) e += R"(<FieldRef field="d"/>)";
    return e + "</Apply>";
  };
  const auto output_error = [](const std::string& expression) {
    return load_error(output_doc(transformed("double", expression)));
  };
  const auto expected = [](const Arity& a) {
    return a.max < 0
               ? std::to_string(a.min) + " or more"
               : (a.min == a.max ? std::to_string(a.min) : std::to_string(a.min) + " to " + std::to_string(a.max));
  };
  for (const Arity& a : kSpec) {
    // One fewer than the least, and one more than the most (fixed arity).
    std::vector<int> wrong = {a.min - 1};
    if (a.max >= 0) wrong.push_back(a.max + 1);
    for (const int n : wrong) {
      const std::string error = output_error(apply(a.name, n));
      const std::string want = std::string("E-ARITY: Apply \"") + a.name + "\" in ";
      const std::string count = "has " + std::to_string(n) + " argument" + (n == 1 ? "" : "s") + "; " + a.name +
                                " takes " + expected(a) + " (BuiltinFunctions.html)";
      CHECK(contains(error, want) && contains(error, count));
      if (!(contains(error, want) && contains(error, count)))
        std::cerr << "  arity " << a.name << " with " << n << ": \"" << error << "\"\n";
    }
  }
  const std::string arity = "E-ARITY";
  // No argument at all, and three for a two-parameter function.
  CHECK(contains(output_error(apply("+", 0)), "has 0 arguments; + takes 2"));
  CHECK(contains(output_error(apply("+", 3)), "has 3 arguments; + takes 2"));
  // An Extension is not an argument (pmml-4-4.xsd Apply: Extension*, then
  // EXPRESSION*; B25): + with an Extension and one FieldRef has 1.
  const std::string ext = R"(<Extension extender="X" name="n" value="v"/>)";
  CHECK(contains(output_error(R"(<Apply function="+">)" + ext + R"(<FieldRef field="d"/></Apply>)"),
                 "has 1 argument; + takes 2"));
  CHECK(contains(output_error(R"(<Apply function="+">)" + ext + ext + R"(</Apply>)"), "has 0 arguments"));
  // Neither mapMissingTo nor invalidValueTreatment makes it a function.
  CHECK(contains(output_error(apply("+", 1, R"( mapMissingTo="7")")), arity));
  CHECK(contains(output_error(apply("+", 1, R"( invalidValueTreatment="asMissing")")), arity));
  // In a TransformationDictionary DerivedField, a LocalTransformations one,
  // nested in a valid Apply, and as if's condition.
  CHECK(contains(load_error(output_doc("", R"(<DerivedField name="t" optype="continuous" dataType="double">)" +
                                               apply("+", 1) + "</DerivedField>")),
                 "E-ARITY: Apply \"+\" in the TransformationDictionary has 1 argument"));
  CHECK(contains(load_error(R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="d" optype="continuous" dataType="double"/>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <RegressionModel functionName="regression">
    <MiningSchema><MiningField name="d"/><MiningField name="y" usageType="target"/></MiningSchema>
    <LocalTransformations><DerivedField name="t" optype="continuous" dataType="double">)" +
                            apply("abs", 2) + R"(</DerivedField></LocalTransformations>
    <RegressionTable intercept="0"><NumericPredictor name="t" coefficient="1"/></RegressionTable>
  </RegressionModel>
</PMML>)"),
                 "E-ARITY: Apply \"abs\" in RegressionModel"));
  CHECK(contains(output_error(R"(<Apply function="+"><FieldRef field="d"/>)" + apply("sqrt", 2) + "</Apply>"),
                 "Apply \"sqrt\""));
  CHECK(contains(output_error(R"(<Apply function="if">)" + apply("isMissing", 0) +
                              R"(<FieldRef field="d"/><FieldRef field="d"/></Apply>)"),
                 "Apply \"isMissing\""));
  // The count comes before the argument types: three arguments to lessThan,
  // one a string against numbers (E-TYPE-ORDER-MIXED at two).
  CHECK(contains(
      output_error(
          R"(<Apply function="lessThan"><FieldRef field="s"/><Constant>1</Constant><Constant>2</Constant></Apply>)"),
      "E-ARITY: Apply \"lessThan\""));
  // Controls that load: the least and the most, with Extensions around them.
  CHECK(output_error(apply("+", 2)).empty());
  CHECK(
      output_error(R"(<Apply function="+">)" + ext + R"(<FieldRef field="d"/><FieldRef field="d"/></Apply>)").empty());
  CHECK(output_error(apply("sum", 1)).empty());
  CHECK(output_error(apply("max", 5)).empty());
  CHECK(output_error(apply("isIn", 2)).empty());
  CHECK(
      output_error(R"(<Apply function="if"><Constant dataType="boolean">true</Constant><FieldRef field="d"/></Apply>)")
          .empty());
  CHECK(output_error(R"(<Apply function="if"><Constant dataType="boolean">true</Constant><FieldRef field="d"/>
        <FieldRef field="d"/></Apply>)")
            .empty());
  CHECK(load_error(output_doc(transformed("string", apply("concat", 2)))).empty());
  CHECK(load_error(output_doc(transformed("string", apply("concat", 4)))).empty());
}

// Design item P4.3c (B53): the condition of `if` is a boolean parameter.
// BuiltinFunctions.html: "<DefineFunction name="if"> <ParameterField name="x"
// dataType="boolean"/> ..."; Functions.html: "boolean dataTypes can not be
// mixed with other types", and "If the dataType for the ParameterField is
// more restrictive than the expression dataType, the PMML document is not
// valid" (Q7). A condition whose static type is a number or a string fails
// the load with E-TYPE-BOOLEAN-MIXED; the base build read a number other
// than 0 as true (integer 2, double 0.5) and a string by its code. An
// untyped condition is typed first (S2: an untyped Constant inherits
// boolean; D21: an untyped MapValues or Discretize is boolean when every
// value is boolean text) and loads. JPMML 1.7.7 refuses each number or
// string at evaluation, but accepts integer 0/1 values (dataType="integer"
// 1, a MapValues dataType="integer" of 1/0) and the string "true": a
// departure, the spec is followed.
static void if_condition() {
  const std::string td =
      R"(<DerivedField name="c" optype="categorical" dataType="boolean"><Apply function="greaterThan">)"
      R"(<FieldRef field="d"/><Constant>0</Constant></Apply></DerivedField>)"
      R"(<DerivedField name="di" optype="continuous" dataType="integer"><FieldRef field="i"/></DerivedField>)";
  const auto apply_if = [](const std::string& condition) {
    return R"(<Apply function="if">)" + condition +
           R"(<Constant dataType="string">T</Constant><Constant dataType="string">F</Constant></Apply>)";
  };
  const auto output_error = [&](const std::string& condition) {
    return load_error(output_doc(transformed("string", apply_if(condition)), td));
  };
  const auto mapvalues = [](const std::string& dt, const std::string& a, const std::string& b) {
    return R"(<MapValues outputColumn="out")" + dt +
           R"(><FieldColumnPair field="s" column="in"/><InlineTable><row><in>a</in><out>)" + a +
           "</out></row><row><in>b</in><out>" + b + "</out></row></InlineTable></MapValues>";
  };
  const auto discretize = [](const std::string& dt) {
    return R"(<Discretize field="d")" + dt +
           R"(><DiscretizeBin binValue="1"><Interval closure="openOpen" leftMargin="0"/></DiscretizeBin>)"
           R"(<DiscretizeBin binValue="0"><Interval closure="openClosed" rightMargin="0"/></DiscretizeBin></Discretize>)";
  };
  const std::string code = "E-TYPE-BOOLEAN-MIXED: Apply \"if\" in RegressionModel: argument 1 of if is ";
  const std::string declared = ", where the parameter is declared boolean";
  const auto refused = [&](const std::string& condition, const std::string& type) {
    const std::string error = output_error(condition);
    const bool ok = contains(error, code + type + declared);
    CHECK(ok);
    if (!ok) std::cerr << "  if condition " << condition << ": \"" << error << "\"\n";
  };
  // Constants of a declared number or string type, 0 and 1 included.
  refused(R"(<Constant dataType="integer">2</Constant>)", "integer");
  refused(R"(<Constant dataType="integer">1</Constant>)", "integer");
  refused(R"(<Constant dataType="integer">0</Constant>)", "integer");
  refused(R"(<Constant dataType="double">0.5</Constant>)", "double");
  refused(R"(<Constant dataType="float">-1</Constant>)", "float");
  refused(R"(<Constant dataType="string">true</Constant>)", "string");
  // Fields, a DerivedField, an Apply and the other expressions.
  refused(R"(<FieldRef field="i"/>)", "integer");
  refused(R"(<FieldRef field="d"/>)", "double");
  refused(R"(<FieldRef field="s"/>)", "string");
  refused(R"(<FieldRef field="di"/>)", "integer");
  refused(R"(<Apply function="+"><FieldRef field="i"/><Constant>0</Constant></Apply>)", "integer");
  refused(
      R"(<NormContinuous field="d"><LinearNorm orig="0" norm="0"/><LinearNorm orig="1" norm="1"/></NormContinuous>)",
      "double");
  refused(mapvalues(R"( dataType="integer")", "1", "0"), "integer");
  refused(discretize(R"( dataType="double")"), "double");
  // D21: an untyped MapValues with a value that is not boolean text takes the
  // enclosing OutputField's string.
  refused(mapvalues("", "2", "0"), "string");
  // An `if` of integer branches as the condition of another.
  refused(R"(<Apply function="if"><FieldRef field="c"/><Constant>1</Constant><Constant>0</Constant></Apply>)",
          "integer");
  // Untyped "true" and "false" as THEN and ELSE are strings (Transformations.html:
  // "The presence of any non-numeric characters ... will result in the Constant
  // being treated as a string"; if's A and B declare no dataType), so the inner
  // if is a string. The base build read its text by code: false for "true".
  refused(R"(<Apply function="if"><FieldRef field="c"/><Constant>true</Constant><Constant>false</Constant></Apply>)",
          "string");
  // An Extension before the condition is not the condition (B25).
  refused(R"(<Extension extender="X" name="n" value="v"/><Constant dataType="integer">2</Constant>)", "integer");
  // In a TransformationDictionary DerivedField.
  CHECK(contains(load_error(output_doc("", R"(<DerivedField name="t" optype="categorical" dataType="string">)" +
                                               apply_if(R"(<FieldRef field="d"/>)") + "</DerivedField>")),
                 "E-TYPE-BOOLEAN-MIXED: Apply \"if\" in the TransformationDictionary: argument 1 of if is double"));
  // Controls: boolean conditions load and take THEN for true, ELSE for false.
  const auto scored = [&](const std::string& condition, const std::string& s, const std::string& d) {
    cpmml::Input input;
    input["s"] = s;
    input["i"] = "1";
    input["d"] = d;
    try {
      const cpmml::Model model = load(output_doc(transformed("string", apply_if(condition)), td));
      return model.evaluate(input).str_outputs()["o"];
    } catch (const std::exception& e) {
      return std::string("ERROR: ") + e.what();
    }
  };
  CHECK(scored(R"(<FieldRef field="c"/>)", "a", "1") == "T");
  CHECK(scored(R"(<FieldRef field="c"/>)", "a", "-1") == "F");
  CHECK(scored(R"(<Apply function="lessThan"><FieldRef field="d"/><Constant>0</Constant></Apply>)", "a", "-1") == "T");
  CHECK(scored(R"(<Constant dataType="boolean">0</Constant>)", "a", "1") == "F");
  // S2: an untyped Constant inherits boolean ("1", "0", "true").
  CHECK(scored("<Constant>1</Constant>", "a", "1") == "T");
  CHECK(scored("<Constant>0</Constant>", "a", "1") == "F");
  CHECK(scored("<Constant>true</Constant>", "a", "1") == "T");
  // D21: untyped MapValues and Discretize whose values are boolean text.
  CHECK(scored(mapvalues("", "1", "0"), "a", "1") == "T");
  CHECK(scored(mapvalues("", "1", "0"), "b", "1") == "F");
  CHECK(scored(mapvalues("", "true", "false"), "b", "1") == "F");
  CHECK(scored(mapvalues(R"( dataType="boolean")", "1", "0"), "a", "1") == "T");
  CHECK(scored(discretize(""), "a", "0.5") == "T");
  CHECK(scored(discretize(""), "a", "-0.5") == "F");
  CHECK(scored(R"(<Apply function="if"><FieldRef field="c"/><Constant dataType="boolean">true</Constant>)"
               R"(<Constant dataType="boolean">false</Constant></Apply>)",
               "a", "-1") == "F");
  // An untyped Constant that is not boolean text was a load error already
  // (E-VALUE-MALFORMED, S2), and a number branch is not a condition.
  CHECK(contains(output_error("<Constant>2</Constant>"), "E-VALUE-MALFORMED"));
  CHECK(load_error(output_doc(transformed("double", R"(<Apply function="if"><FieldRef field="c"/><FieldRef field="i"/>)"
                                                    R"(<FieldRef field="d"/></Apply>)"),
                              td))
            .empty());
}

// Design item P4.8 (the rest of B53): not, and and or take boolean arguments.
// BuiltinFunctions.html, not: "<DefineFunction name="not" ...>
// <ParameterField name="x" dataType="boolean"/>"; and, or: "Evaluate the
// results of two or more boolean values"; Functions.html: "boolean dataTypes
// can not be mixed with other types", and "If the dataType for the
// ParameterField is more restrictive than the expression dataType, the PMML
// document is not valid" (Q7). An argument whose static type is a number or a
// string fails the load with E-TYPE-BOOLEAN-MIXED, as if's condition does
// (P4.3c, D36); the base build scored not(FieldRef integer) (false for 2, true
// for 0) and refused and/or as unsupported. S2 differs between them: not's
// ParameterField declares boolean, so an untyped Constant 1 inherits it; and
// and or have no ParameterField (bind/typing.h parameter_type), so an untyped
// "1" is an integer and "true" a string, both refused. JPMML 1.7.7 refuses
// each number or string at evaluation (TypeCheckException "Expected boolean
// value, got integer value") but accepts the values 1/0 and the strings
// "true"/"false": a departure (D36's), the spec is followed.
static void boolean_arguments() {
  const std::string td =
      R"(<DerivedField name="c" optype="categorical" dataType="boolean"><Apply function="greaterThan">)"
      R"(<FieldRef field="d"/><Constant>0</Constant></Apply></DerivedField>)"
      R"(<DerivedField name="di" optype="continuous" dataType="integer"><FieldRef field="i"/></DerivedField>)";
  const std::string c = R"(<FieldRef field="c"/>)";
  const auto call = [](const std::string& function, const std::string& args) {
    return R"(<Apply function=")" + function + R"(">)" + args + "</Apply>";
  };
  const auto output_error = [&](const std::string& expression) {
    return load_error(output_doc(transformed("boolean", expression), td));
  };
  const auto refused = [&](const std::string& expression, const std::string& function, int position,
                           const std::string& type) {
    const std::string error = output_error(expression);
    const std::string want = "E-TYPE-BOOLEAN-MIXED: Apply \"" + function + "\" in RegressionModel: argument " +
                             std::to_string(position) + " of " + function + " is " + type +
                             ", where the parameter is declared boolean";
    const bool ok = contains(error, want);
    CHECK(ok);
    if (!ok) std::cerr << "  " << expression << ": \"" << error << "\"\n";
  };
  const std::string mapvalues_int =
      R"(<MapValues outputColumn="out" dataType="integer"><FieldColumnPair field="s" column="in"/>)"
      R"(<InlineTable><row><in>a</in><out>1</out></row><row><in>b</in><out>0</out></row></InlineTable></MapValues>)";
  // not: fields, typed Constants (0 and 1 included), an Apply, a MapValues.
  refused(call("not", R"(<FieldRef field="i"/>)"), "not", 1, "integer");
  refused(call("not", R"(<FieldRef field="d"/>)"), "not", 1, "double");
  refused(call("not", R"(<FieldRef field="s"/>)"), "not", 1, "string");
  refused(call("not", R"(<FieldRef field="di"/>)"), "not", 1, "integer");
  refused(call("not", R"(<Constant dataType="integer">1</Constant>)"), "not", 1, "integer");
  refused(call("not", R"(<Constant dataType="integer">0</Constant>)"), "not", 1, "integer");
  refused(call("not", R"(<Constant dataType="string">true</Constant>)"), "not", 1, "string");
  refused(call("not", R"(<Apply function="+"><FieldRef field="i"/><Constant>0</Constant></Apply>)"), "not", 1,
          "integer");
  refused(call("not", mapvalues_int), "not", 1, "integer");
  refused(call("not", R"(<Extension extender="X" name="n" value="v"/><FieldRef field="i"/>)"), "not", 1, "integer");
  // and, or: every argument is checked, at its position after Extension*.
  refused(call("and", c + R"(<FieldRef field="i"/>)"), "and", 2, "integer");
  refused(call("and", R"(<FieldRef field="d"/>)" + c), "and", 1, "double");
  refused(call("or", c + c + R"(<FieldRef field="s"/>)"), "or", 3, "string");
  refused(call("or", c + R"(<Extension extender="X" name="n" value="v"/><Constant dataType="integer">1</Constant>)"),
          "or", 2, "integer");
  refused(call("and", c + R"(<Constant dataType="string">true</Constant>)"), "and", 2, "string");
  refused(call("or", c + mapvalues_int), "or", 2, "integer");
  refused(call("and", c + R"(<Apply function="if">)" + c + "<Constant>1</Constant><Constant>0</Constant></Apply>"),
          "and", 2, "integer");
  // S2: and and or declare no ParameterField, so untyped Constants are inferred.
  refused(call("and", c + "<Constant>1</Constant>"), "and", 2, "integer");
  refused(call("or", "<Constant>true</Constant>" + c), "or", 1, "string");
  // In a TransformationDictionary DerivedField.
  CHECK(contains(load_error(output_doc("", td + R"(<DerivedField name="t" optype="categorical" dataType="boolean">)" +
                                               call("or", c + R"(<FieldRef field="d"/>)") + "</DerivedField>")),
                 "E-TYPE-BOOLEAN-MIXED: Apply \"or\" in the TransformationDictionary: argument 2 of or is double"));
  // Controls: boolean arguments load and score; the result is read through
  // if(result, "true", "false"), a string OutputField (a missing result, a
  // missing condition, gives no "o").
  const auto scored = [&](const std::string& expression, const std::string& s, const std::string& d) {
    cpmml::Input input;
    input["s"] = s;
    input["i"] = "1";
    if (!d.empty()) input["d"] = d;
    try {
      const cpmml::Model model = load(output_doc(
          transformed("string", R"(<Apply function="if">)" + expression +
                                    R"(<Constant dataType="string">true</Constant><Constant dataType="string">false</Constant></Apply>)"),
          td));
      const auto out = model.evaluate(input).str_outputs();
      const auto it = out.find("o");
      return it == out.end() ? std::string("<missing>") : it->second;
    } catch (const std::exception& e) {
      return std::string("ERROR: ") + e.what();
    }
  };
  const std::string t = R"(<Constant dataType="boolean">true</Constant>)";
  const std::string f = R"(<Constant dataType="boolean">false</Constant>)";
  CHECK(scored(call("not", c), "a", "1") == "false");
  CHECK(scored(call("not", c), "a", "-1") == "true");
  // S2: not's parameter is declared boolean, so an untyped 1 or false is one.
  CHECK(scored(call("not", "<Constant>1</Constant>"), "a", "1") == "false");
  CHECK(scored(call("not", "<Constant>false</Constant>"), "a", "1") == "true");
  CHECK(scored(call("and", c + t), "a", "1") == "true");
  CHECK(scored(call("and", c + t), "a", "-1") == "false");
  CHECK(scored(call("and", t + t + t + t + c), "a", "1") == "true");  // five: ArgBuffer on the heap
  CHECK(scored(call("and", t + t + f + t + c), "a", "1") == "false");
  CHECK(scored(call("or", c + f), "a", "1") == "true");
  CHECK(scored(call("or", c + f), "a", "-1") == "false");
  CHECK(scored(call("or", f + f + f + f + c), "a", "1") == "true");
  CHECK(scored(call("or", c + R"(<Apply function="isMissing"><FieldRef field="s"/></Apply>)"), "a", "-1") == "false");
  CHECK(scored(call("not", call("or", c + call("and", c + f))), "a", "-1") == "true");
  // A missing input gives missing ("any missing inputs to a built-in function
  // will result in a missing value being returned"), with no three-valued
  // logic: or(missing, true) and and(missing, false) are missing, and
  // mapMissingTo is returned instead.
  CHECK(scored(call("or", c + t), "a", "") == "<missing>");
  CHECK(scored(call("and", c + f), "a", "") == "<missing>");
  CHECK(scored(R"(<Apply function="and" mapMissingTo="true">)" + c + f + "</Apply>", "a", "") == "true");
  CHECK(scored(R"(<Apply function="or" defaultValue="false">)" + c + t + "</Apply>", "a", "") == "false");
}

// The writer whose text the reader takes back: predictions travel between
// evaluators as Java text (java_format.h: ensemble combination, Targets, KNN),
// read with from_java_text, so every double -- non-finite included -- must
// come out in a form that reader accepts. The input reader stays XSD-strict:
// Java's "Infinity" is not an input value.
static void writer_round_trip() {
  const double inf = std::numeric_limits<double>::infinity();
  CHECK(java::double_text(inf) == "Infinity");
  CHECK(java::double_text(-inf) == "-Infinity");
  CHECK(java::double_text(std::numeric_limits<double>::quiet_NaN()) == "NaN");
  CHECK(java::double_text(-std::numeric_limits<double>::quiet_NaN()) == "NaN");
  CHECK(java::double_text(2.5) == "2.5");
  for (const double value : {inf, -inf, 0.0, -1.25, 1e300, 0.1, std::numeric_limits<double>::max(),
                             std::numeric_limits<double>::denorm_min()})
    CHECK(from_java_text(java::double_text(value)) == value);
  CHECK(std::isnan(from_java_text(java::double_text(std::numeric_limits<double>::quiet_NaN()))));
  CHECK(throws<cpmml::ParsingException>([] { ::to_double("Infinity"); }));
}

// Design item P2.8b3: the compiled surrogate (core/fastpredicate.h) caught
// every cpmml::Exception an operand threw and went on to the next operand, so
// an error behaved as UNKNOWN. TreeModel.html: "The cascaded predicates are
// applied when the primary predicate evaluates to UNKNOWN", "An expression
// surrogate(a,b) is equivalent to if not unknown(a) then a else b", and "A
// SimplePredicate <Field> <Operator> <Value> evaluates to UNKNOWN if the value
// of Field is missing"; an error is none of these. JPMML 1.7.7, probed with a
// TreeModel whose Node predicate is surrogate(d < 5, y < 5), d = ln(x), y = 1:
// x = -1 throws 'Function "ln" returned invalid value' and a missing x
// 'Function "ln" cannot accept missing value', inside the surrogate exactly as
// with the plain predicate d < 5, never taking y < 5. No operand cPMML
// compiles throws per record today (a missing input is UNKNOWN, everything
// else is a load error), so the operands that throw here are written for the
// test.
static void surrogate_errors() {
  using R = PredicateResult;
  using Fn = std::function<R(const Sample&)>;
  using Op = PredicateOpType::PredicateOpTypeValue;
  // The compound operators of BoundPredicates and Predicate
  // (cpmml::predicate::combine), over operands written for the test.
  const auto compound = [](Op op, const Sample& s, const std::vector<Fn>& operands) {
    return cpmml::predicate::combine(op, operands.size(), [&](std::size_t i) { return operands[i](s); });
  };
  const auto surrogate = [&](const Sample& s, const std::vector<Fn>& operands) {
    return compound(Op::SURROGATE, s, operands);
  };
  const auto _and = [&](const Sample& s, const std::vector<Fn>& operands) { return compound(Op::AND, s, operands); };
  const auto _or = [&](const Sample& s, const std::vector<Fn>& operands) { return compound(Op::OR, s, operands); };
  const Sample sample(1);
  int evaluated = 0;
  const Fn unknown = [&](const Sample&) {
    ++evaluated;
    return R::UNKNOWN;
  };
  const Fn yes = [&](const Sample&) {
    ++evaluated;
    return R::TRUE_;
  };
  const Fn no = [&](const Sample&) {
    ++evaluated;
    return R::FALSE_;
  };
  const Fn missing_error = [&](const Sample&) -> R {
    ++evaluated;
    throw cpmml::MissingValueException("operand error");
  };
  const Fn invalid_error = [&](const Sample&) -> R {
    ++evaluated;
    throw cpmml::InvalidValueException("operand invalid");
  };
  const auto message = [&](const std::vector<Fn>& operands) -> std::string {
    try {
      surrogate(sample, operands);
    } catch (const cpmml::Exception& e) {
      return e.what();
    }
    return "";
  };

  // An error from the primary ends the evaluation, with the operand's own
  // exception and message, and no surrogate is tried.
  evaluated = 0;
  CHECK(throws<cpmml::MissingValueException>([&] { surrogate(sample, {missing_error, yes}); }));
  CHECK(evaluated == 1);
  CHECK(message({missing_error, yes}) == "operand error");
  CHECK(throws<cpmml::InvalidValueException>([&] { surrogate(sample, {invalid_error, no}); }));
  CHECK(message({invalid_error, no}) == "operand invalid");
  // The same error as the operand gives alone.
  CHECK(throws<cpmml::MissingValueException>([&] { missing_error(sample); }));
  // An error from a surrogate reached after an UNKNOWN primary, and from the
  // last one.
  evaluated = 0;
  CHECK(throws<cpmml::InvalidValueException>([&] { surrogate(sample, {unknown, invalid_error, yes}); }));
  CHECK(evaluated == 2);
  CHECK(throws<cpmml::MissingValueException>([&] { surrogate(sample, {unknown, unknown, missing_error}); }));
  // Through the enclosing compound predicates.
  const Fn inner = [&](const Sample& s) { return surrogate(s, {missing_error, yes}); };
  CHECK(throws<cpmml::MissingValueException>([&] { _and(sample, {yes, inner}); }));
  CHECK(throws<cpmml::MissingValueException>([&] { _or(sample, {no, inner}); }));
  CHECK(throws<cpmml::MissingValueException>([&] { surrogate(sample, {unknown, inner, yes}); }));

  // Controls: a result that is not UNKNOWN wins and the operands after it are
  // not evaluated, an error among them included.
  evaluated = 0;
  CHECK(surrogate(sample, {yes, missing_error}) == R::TRUE_);
  CHECK(surrogate(sample, {no, missing_error}) == R::FALSE_);
  CHECK(evaluated == 2);
  CHECK(surrogate(sample, {unknown, yes, missing_error}) == R::TRUE_);
  CHECK(surrogate(sample, {unknown, no}) == R::FALSE_);
  CHECK(surrogate(sample, {unknown, unknown}) == R::UNKNOWN);
  // Compiled from Predicate: a missing input is UNKNOWN, not an error.
  Sample two(2);
  two.change_value(1, Value(3.0));
  const Predicate lt0 = Predicate::simple(0, PredicateOpType::PredicateOpTypeValue::LESS_THAN, Value(5.0));
  const Predicate lt1 = Predicate::simple(1, PredicateOpType::PredicateOpTypeValue::LESS_THAN, Value(5.0));
  const Predicate gt1 = Predicate::simple(1, PredicateOpType::PredicateOpTypeValue::GREATER_THAN, Value(5.0));
  BoundPredicates bound;
  const std::uint32_t fast = bound.add(Predicate({lt0, gt1}, PredicateOpType::PredicateOpTypeValue::SURROGATE));
  const std::uint32_t lt0_lt1 = bound.add(Predicate({lt0, lt1}, PredicateOpType::PredicateOpTypeValue::SURROGATE));
  const std::uint32_t lt0_lt0 = bound.add(Predicate({lt0, lt0}, PredicateOpType::PredicateOpTypeValue::SURROGATE));
  CHECK(bound.evaluate(fast, two) == R::FALSE_);
  CHECK(bound.evaluate(lt0_lt1, two) == R::TRUE_);
  CHECK(bound.evaluate(lt0_lt0, two) == R::UNKNOWN);
  two.change_value(0, Value(1.0));
  CHECK(bound.evaluate(fast, two) == R::TRUE_);
}

// Design items P5, P6.3: a tree's BoundPredicates answer exactly what the
// Predicate they are compiled from answers (Predicate::evaluate_typed), for
// every operator and every kind of operand and value: a pooled string, one
// the pool lacks, an edit of a pooled string (the string of its new text since
// P6.1: pooled ABC, or unseen ABCD), numbers (a number equal to a string's
// pool code included), ±INF and NaN, a boolean and a boolean result held as
// the Double 1 or 0, missing; a pair of no common type (a string ordered
// against a number, a boolean against a number) throws on both paths (the
// binder reads a predicate's value in its field's type, so it is a bug). Then
// the typed rules themselves (§2.7, P6.3): a number against a string by its
// Java text (D2), never by the string's code (B18); integer x float in float
// (D1); ±INF against the same infinity and NaN UNKNOWN (D9, B44); an ordinal
// string's declared order.
static void bound_predicates() {
  using Op = PredicateOpType::PredicateOpTypeValue;
  using R = PredicateResult;
  auto document = std::make_shared<cpmml::DocumentStrings>();
  const cpmml::StringScope load(cpmml::StringScope::Loading{}, document);
  const Value abc = Value::string("abc");
  const Value xyz = Value::string("xyz");
  const Value pooled_up = Value::string("ABC");
  const Value text25 = Value::string("2.5");
  const Value low = Value::string("low");
  const Value mid = Value::string("mid");
  const Value high = Value::string("high");
  const auto order = std::make_shared<const cpmml::compare::OrdinalOrder>(std::vector<std::string>{"low", "mid", "high"});
  document->pool.freeze();
  const cpmml::StringScope score(cpmml::StringScope::Scoring{}, *document);
  Value edited = abc;
  edited.uppercase();
  Value edited_unseen = Value::string("abcd");
  edited_unseen.uppercase();
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<Value> operands = {abc,
                                       xyz,
                                       Value::string("never named"),
                                       Value::string("another"),
                                       edited,
                                       edited_unseen,
                                       Value(cpmml::legacy::code_of(abc)),
                                       Value(-1.0),
                                       Value(2.5),
                                       Value(cpmml::types::Integer{3}),
                                       Value(cpmml::types::Float{2.5f}),
                                       Value(inf),
                                       Value(-inf),
                                       Value(nan),
                                       Value(cpmml::types::Boolean{true}),
                                       Value(1.0),
                                       Value()};
  const std::vector<Value> constants = {abc,      xyz,        text25, Value(cpmml::legacy::code_of(xyz)), Value(-1.0),
                                        Value(2.5), Value(inf), Value(nan), Value(cpmml::types::Integer{3}),
                                        Value(cpmml::types::Float{2.5f}), Value(cpmml::types::Boolean{true})};
  // The answer, or 3 for a throw (no common type).
  const auto answer = [](const auto& f) -> int {
    try {
      return static_cast<int>(f());
    } catch (const std::logic_error&) {
      return 3;
    }
  };
  int compared = 0, thrown = 0;
  for (const Op op : {Op::EQUAL, Op::NOT_EQUAL, Op::LESS_THAN, Op::LESS_OR_EQUAL, Op::GREATER_THAN,
                      Op::GREATER_OR_EQUAL}) {
    for (const Value& c : constants) {
      BoundPredicates bound;
      const Predicate tree = Predicate::simple(0, op, c);
      const std::uint32_t i = bound.add(tree);
      for (const Value& x : operands) {
        Sample sample(1);
        sample.change_value(0, x);
        const int a = answer([&] { return bound.evaluate(i, sample); });
        CHECK(a == answer([&] { return tree.evaluate(sample); }));
        thrown += a == 3;
        compared++;
      }
    }
  }
  CHECK(compared == 6 * 11 * 17 && thrown > 0);
  // The expected answers of the rules themselves.
  BoundPredicates bound;
  const std::uint32_t eq_abc = bound.add(Predicate::simple(0, Op::EQUAL, abc));
  const std::uint32_t ne_abc = bound.add(Predicate::simple(0, Op::NOT_EQUAL, abc));
  const std::uint32_t eq_up = bound.add(Predicate::simple(0, Op::EQUAL, pooled_up));
  const std::uint32_t eq_t25 = bound.add(Predicate::simple(0, Op::EQUAL, text25));
  const std::uint32_t eq_inf = bound.add(Predicate::simple(0, Op::EQUAL, Value(inf)));
  const std::uint32_t le_inf = bound.add(Predicate::simple(0, Op::LESS_OR_EQUAL, Value(inf)));
  const std::uint32_t lt_inf = bound.add(Predicate::simple(0, Op::LESS_THAN, Value(inf)));
  const std::uint32_t gt_1 = bound.add(Predicate::simple(0, Op::GREATER_THAN, Value(1.0)));
  const std::uint32_t ne_1 = bound.add(Predicate::simple(0, Op::NOT_EQUAL, Value(1.0)));
  const std::uint32_t eq_f = bound.add(Predicate::simple(0, Op::EQUAL, Value(cpmml::types::Float{16777216.0f})));
  const std::uint32_t eq_true = bound.add(Predicate::simple(0, Op::EQUAL, Value(cpmml::types::Boolean{true})));
  const std::uint32_t lt_mid = bound.add(Predicate::simple(0, Op::LESS_THAN, mid, order));
  const std::uint32_t ge_mid = bound.add(Predicate::simple(0, Op::GREATER_OR_EQUAL, mid, order));
  const std::uint32_t lt_mid_units = bound.add(Predicate::simple(0, Op::LESS_THAN, mid));
  Sample s(1);
  const auto at = [&](const Value& v, std::uint32_t i) {
    s.change_value(0, v);
    return bound.evaluate(i, s);
  };
  CHECK(at(edited, eq_abc) == R::FALSE_);  // P6.1, B2: uppercase(abc) is not abc
  CHECK(at(edited, ne_abc) == R::TRUE_);
  CHECK(at(edited, eq_up) == R::TRUE_);  // P6.1, B2: it is ABC
  CHECK(at(edited_unseen, eq_abc) == R::FALSE_ && at(edited_unseen, eq_up) == R::FALSE_);
  CHECK(at(Value::string("never named"), eq_abc) == R::FALSE_);  // a text the pool lacks equals no value
  CHECK(at(Value::string("never named"), ne_abc) == R::TRUE_);
  // B18 (P6.3): the number of abc's code is not abc; a number is its Java text (D2).
  CHECK(at(Value(cpmml::legacy::code_of(abc)), eq_abc) == R::FALSE_);
  CHECK(at(Value(cpmml::legacy::code_of(abc)), ne_abc) == R::TRUE_);
  CHECK(at(Value(2.5), eq_t25) == R::TRUE_ && at(Value(cpmml::types::Float{2.5f}), eq_t25) == R::TRUE_);
  CHECK(at(Value(cpmml::types::Integer{2}), eq_t25) == R::FALSE_);
  // D9, B44: INF against INF and NaN against anything are UNKNOWN.
  CHECK(at(Value(inf), eq_inf) == R::UNKNOWN && at(Value(inf), le_inf) == R::UNKNOWN &&
        at(Value(inf), lt_inf) == R::UNKNOWN);
  CHECK(at(Value(-inf), eq_inf) == R::FALSE_ && at(Value(-inf), lt_inf) == R::TRUE_ && at(Value(5.0), le_inf) == R::TRUE_);
  CHECK(at(Value(inf), gt_1) == R::TRUE_ && at(Value(-inf), gt_1) == R::FALSE_);
  CHECK(at(Value(nan), gt_1) == R::UNKNOWN && at(Value(nan), ne_1) == R::UNKNOWN && at(Value(nan), eq_inf) == R::UNKNOWN);
  CHECK(at(Value(cpmml::types::Float{std::numeric_limits<float>::infinity()}), eq_inf) == R::UNKNOWN);
  // D1: integer x float compares in float (16777217 is the float 16777216).
  CHECK(at(Value(cpmml::types::Integer{16777217}), eq_f) == R::TRUE_);
  CHECK(at(Value(cpmml::types::Integer{16777218}), eq_f) == R::FALSE_);
  // Two integers compare exactly, beyond 2^53 too (not in double).
  {
    BoundPredicates b3;
    const std::uint32_t eq_big = b3.add(Predicate::simple(0, Op::EQUAL, Value(cpmml::types::Integer{9007199254740992})));
    const std::uint32_t lt_big = b3.add(Predicate::simple(0, Op::LESS_THAN, Value(cpmml::types::Integer{9007199254740993})));
    Sample t(1);
    t.change_value(0, Value(cpmml::types::Integer{9007199254740993}));
    CHECK(b3.evaluate(eq_big, t) == R::FALSE_ && b3.evaluate(lt_big, t) == R::FALSE_);
    t.change_value(0, Value(cpmml::types::Integer{9007199254740992}));
    CHECK(b3.evaluate(eq_big, t) == R::TRUE_ && b3.evaluate(lt_big, t) == R::TRUE_);
  }
  // A boolean, and a boolean result held as the Double 1 or 0.
  CHECK(at(Value(cpmml::types::Boolean{true}), eq_true) == R::TRUE_ && at(Value(1.0), eq_true) == R::TRUE_ &&
        at(Value(0.0), eq_true) == R::FALSE_);
  CHECK(throws<std::logic_error>([&] { at(Value(2.0), eq_true); }));  // no boolean: no common type
  // §2.7: an ordinal string's declared order; without one, code units.
  CHECK(at(low, lt_mid) == R::TRUE_ && at(high, lt_mid) == R::FALSE_ && at(mid, lt_mid) == R::FALSE_);
  CHECK(at(high, ge_mid) == R::TRUE_ && at(low, ge_mid) == R::FALSE_);
  CHECK(at(Value::string("never named"), lt_mid) == R::UNKNOWN);  // outside the Values: no place in the order
  CHECK(at(high, lt_mid_units) == R::TRUE_ && at(xyz, lt_mid_units) == R::FALSE_);
  // L4: two strings the pool lacks are not equal and not ordered equal.
  {
    BoundPredicates b2;
    const Value a1 = Value::string("aaa unseen");
    const std::uint32_t le = b2.add(Predicate::simple(0, Op::LESS_OR_EQUAL, abc));
    const std::uint32_t ge = b2.add(Predicate::simple(0, Op::GREATER_OR_EQUAL, abc));
    Sample t(1);
    t.change_value(0, a1);
    CHECK(b2.evaluate(le, t) == R::TRUE_ && b2.evaluate(ge, t) == R::FALSE_);
  }
  CHECK(at(Value(), eq_abc) == R::UNKNOWN && at(Value(), ne_abc) == R::UNKNOWN && at(Value(), eq_inf) == R::UNKNOWN);
  // The untyped Predicate (an Interval's margins) stays IEEE: INF <= INF.
  CHECK(Predicate(0, Op::LESS_OR_EQUAL, Value(inf)).evaluate(Value(inf)) == R::TRUE_);
  CHECK(throws<std::logic_error>([&] { BoundPredicates().add(Predicate(0, Op::EQUAL, Value(1.0))); }));
  // Sets, both containers (SET_THRESHOLD), against the tree.
  for (const bool hashed : {false, true}) {
    for (const Op op : {Op::IS_IN, Op::IS_NOT_IN}) {
      for (const std::vector<Value>& members :
           {std::vector<Value>{abc, text25}, std::vector<Value>{Value(2.5), Value(inf)},
            std::vector<Value>{Value(cpmml::types::Float{2.5f})}}) {
        BoundPredicates sets;
        const Predicate tree = Predicate::simple_set(0, op, members, hashed);
        const std::uint32_t i = sets.add(tree);
        for (const Value& x : operands) {
          if (std::holds_alternative<cpmml::types::Boolean>(x.typed())) continue;  // no common type
          Sample sample(1);
          sample.change_value(0, x);
          CHECK(answer([&] { return sets.evaluate(i, sample); }) == answer([&] { return tree.evaluate(sample); }));
        }
      }
      // The rules: a number against strings by its text (D2), INF against a
      // set holding INF and NaN UNKNOWN (D9), INF against one without FALSE.
      BoundPredicates sets;
      const std::uint32_t strings = sets.add(Predicate::simple_set(0, op, {abc, text25}, hashed));
      const std::uint32_t numbers = sets.add(Predicate::simple_set(0, op, {Value(2.5), Value(inf)}, hashed));
      const std::uint32_t finite = sets.add(Predicate::simple_set(0, op, {Value(2.5)}, hashed));
      const R yes = op == Op::IS_IN ? R::TRUE_ : R::FALSE_;
      const R no = op == Op::IS_IN ? R::FALSE_ : R::TRUE_;
      Sample t(1);
      const auto in = [&](const Value& v, std::uint32_t i) {
        t.change_value(0, v);
        return sets.evaluate(i, t);
      };
      CHECK(in(Value(2.5), strings) == yes && in(Value(cpmml::legacy::code_of(abc)), strings) == no);
      CHECK(in(Value::string("2.5"), numbers) == yes && in(Value::string("2.50"), numbers) == no);
      CHECK(in(Value(inf), numbers) == R::UNKNOWN && in(Value(nan), numbers) == R::UNKNOWN);
      CHECK(in(Value(inf), finite) == no && in(Value(nan), finite) == R::UNKNOWN && in(Value(-inf), numbers) == no);
      CHECK(in(Value(2.5), numbers) == yes && in(Value(), numbers) == R::UNKNOWN);
      // Two integers compare exactly, beyond 2^53 too, where one double key
      // holds 2^53 and 2^53 + 1: a big member, or a big probe.
      const Value big0(cpmml::types::Integer{9007199254740992});
      const Value big1(cpmml::types::Integer{9007199254740993});
      const std::uint32_t with_big1 = sets.add(Predicate::simple_set(0, op, {big1, Value(cpmml::types::Integer{5})}, hashed));
      const std::uint32_t with_big0 = sets.add(Predicate::simple_set(0, op, {big0, Value(cpmml::types::Integer{5})}, hashed));
      CHECK(in(big0, with_big1) == no && in(big1, with_big1) == yes && in(Value(cpmml::types::Integer{5}), with_big1) == yes);
      CHECK(in(big1, with_big0) == no && in(big0, with_big0) == yes);
      CHECK(in(Value(cpmml::types::Integer{-9007199254740993}), with_big0) == no);
      CHECK(in(Value(cpmml::types::Integer{5}), with_big0) == yes && in(Value(cpmml::types::Integer{6}), with_big0) == no);
    }
  }
}

// P6.3 (§2.7, Q7): a comparison of a boolean with a value of another type has
// no common type, a load error in the binder's words (E-TYPE-BOOLEAN-MIXED).
// Functions.html: "The various date, time and dateTime as well as boolean
// dataTypes can not be mixed with other types in a defined function without
// explicitly defining the expected output dataType". These are the three
// cells fix_typed_equal_mixed had (e_b_ct, e_b_c1, e_s_b) and their
// neighbours; each document loads on base 49847ca, which compared the
// boolean's 1 or 0 with the other value's double (a string's pool code).
// JPMML 1.7.7 converts the second operand to the first's type (equal(b,
// "true") and equal(b, 1) true for b = true, equal(s, b) by text).
static void boolean_mixed() {
  const auto doc = [](const std::string& expression) {
    return std::string(R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="b" optype="categorical" dataType="boolean"/>
    <DataField name="s" optype="categorical" dataType="string"/>
    <DataField name="i" optype="continuous" dataType="integer"/>
    <DataField name="d" optype="continuous" dataType="double"/>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <RegressionModel functionName="regression">
    <MiningSchema><MiningField name="b"/><MiningField name="s"/><MiningField name="i"/><MiningField name="d"/>
      <MiningField name="y" usageType="target"/></MiningSchema>
    <Output>
      <OutputField name="o" dataType="string" feature="transformedValue">)") +
           expression + R"(</OutputField>
    </Output>
    <RegressionTable intercept="1"/>
  </RegressionModel>
</PMML>)";
  };
  const std::string code = "E-TYPE-BOOLEAN-MIXED: Apply \"";
  CHECK(contains(load_error(doc(R"(<Apply function="equal"><FieldRef field="b"/><Constant dataType="string">true</Constant></Apply>)")),
                 code + "equal\" in RegressionModel compares boolean with string"));
  CHECK(contains(load_error(doc(R"(<Apply function="equal"><FieldRef field="b"/><Constant>1</Constant></Apply>)")),
                 "compares boolean with integer"));
  CHECK(contains(load_error(doc(R"(<Apply function="equal"><FieldRef field="s"/><FieldRef field="b"/></Apply>)")),
                 "compares string with boolean"));
  CHECK(contains(load_error(doc(R"(<Apply function="notEqual"><FieldRef field="d"/><FieldRef field="b"/></Apply>)")),
                 "compares double with boolean"));
  CHECK(contains(load_error(doc(R"(<Apply function="lessThan"><FieldRef field="b"/><FieldRef field="i"/></Apply>)")),
                 code + "lessThan\""));
  CHECK(contains(load_error(doc(R"(<Apply function="isIn"><FieldRef field="b"/><Constant dataType="boolean">true</Constant><Constant>0</Constant></Apply>)")),
                 code + "isIn\" in RegressionModel compares boolean with integer"));
  CHECK(contains(load_error(doc(R"(<Apply function="isNotIn"><FieldRef field="i"/><Constant>2</Constant><FieldRef field="b"/></Apply>)")),
                 "compares integer with boolean"));
  // Controls: boolean against boolean, and the other types among themselves.
  CHECK(load_error(doc(R"(<Apply function="equal"><FieldRef field="b"/><Constant dataType="boolean">true</Constant></Apply>)")).empty());
  // (Ordering the categorical b is no type mix: it fails as a categorical
  // ordering, P6.22.)
  CHECK(contains(load_error(doc(R"(<Apply function="lessThan"><FieldRef field="b"/><FieldRef field="b"/></Apply>)")),
                 "E-CATEGORICAL-ORDERING: Apply \"lessThan\" in RegressionModel: categorical field \"b\""));
  CHECK(load_error(doc(R"(<Apply function="isIn"><FieldRef field="b"/><Constant dataType="boolean">true</Constant><Constant dataType="boolean">0</Constant></Apply>)")).empty());
  // An untyped Constant true is a string (Transformations.html, Constant: a
  // Constant is a number only when it "consists solely of numbers"), so it
  // mixes too (JPMML 1.7.7 reads it as the boolean).
  CHECK(contains(load_error(doc(R"(<Apply function="equal"><FieldRef field="b"/><Constant>true</Constant></Apply>)")),
                 "compares boolean with string"));
  CHECK(load_error(doc(R"(<Apply function="equal"><FieldRef field="s"/><FieldRef field="i"/></Apply>)")).empty());
  CHECK(load_error(doc(R"(<Apply function="equal"><FieldRef field="d"/><Constant dataType="string">3</Constant></Apply>)")).empty());
}

// ---- P6.9: D47, a document string outside an ordinal field's Values --------
//
// DataDictionary.html: "For ordinal fields, if a sequence of Value elements
// is given, the sequence defines the ascending order". A string that is none
// of the Values has no place in that order, so an ordering (lessThan,
// lessOrEqual, greaterThan, greaterOrEqual) of the field against such a
// document string (a Constant operand, either side, typed or untyped; a
// SimplePredicate's value) has no answer for any record: a load error,
// E-ORDINAL-VALUE-UNKNOWN, naming the field, the value and the Values
// (decided 2026-11-20 after P6.4). Equality and isIn need no order and load.
// Each refused document loads on base e7f42de, which gave every record a
// missing result (an Apply) or UNKNOWN (a predicate). JPMML 1.7.7 refuses
// the same comparisons per record ('Values "high" and "zzz" cannot be
// ordered', EvaluationException), not at load.
static void ordinal_value_unknown() {
  const auto doc = [](const std::string& expression, const std::string& td = "", const std::string& mining_o = "",
                      const std::string& mining_s = "") {
    return std::string(R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="o" optype="ordinal" dataType="string"><Value value="low"/><Value value="mid"/><Value value="high"/><Value value="x" property="invalid"/></DataField>
    <DataField name="k" optype="categorical" dataType="string"><Value value="low"/><Value value="mid"/></DataField>
    <DataField name="n" optype="ordinal" dataType="string"/>
    <DataField name="s" optype="categorical" dataType="string"/>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>)") +
           td + R"(
  <RegressionModel functionName="regression">
    <MiningSchema><MiningField name="o"/><MiningField name="k")" +
           mining_o +
           R"(/><MiningField name="n"/><MiningField name="s")" + mining_s +
           R"(/><MiningField name="y" usageType="target"/></MiningSchema>
    <Output>
      <OutputField name="t" dataType="string" feature="transformedValue">)" +
           expression + R"(</OutputField>
    </Output>
    <RegressionTable intercept="1"/>
  </RegressionModel>
</PMML>)";
  };
  const std::string code = "E-ORDINAL-VALUE-UNKNOWN: ";
  const std::string basis =
      "(Values \"low\", \"mid\", \"high\"; DataDictionary.html: \"For ordinal fields, if a sequence of Value elements "
      "is given, the sequence defines the ascending order\": a value outside it has no place in the order, D47)";
  // Every ordering, a typed Constant on the right; the message names the
  // function, the model, the value, the field and the valid Values.
  for (const std::string f : {"lessThan", "lessOrEqual", "greaterThan", "greaterOrEqual"})
    CHECK(load_error(doc("<Apply function=\"" + f +
                         "\"><FieldRef field=\"o\"/><Constant dataType=\"string\">zzz</Constant></Apply>")) ==
          code + "Apply \"" + f + "\" in RegressionModel: \"zzz\" is not a Value of ordinal field \"o\" " + basis);
  // On the left, untyped (a string: Transformations.html, Constant).
  CHECK(contains(load_error(doc(R"(<Apply function="lessThan"><Constant>zzz</Constant><FieldRef field="o"/></Apply>)")),
                 code + "Apply \"lessThan\" in RegressionModel: \"zzz\" is not a Value"));
  // Values are texts: case, a trailing blank, an invalid Value, the empty string.
  CHECK(contains(load_error(doc(R"(<Apply function="lessThan"><FieldRef field="o"/><Constant>Mid</Constant></Apply>)")),
                 "\"Mid\" is not a Value"));
  CHECK(
      contains(load_error(doc(R"(<Apply function="lessThan"><FieldRef field="o"/><Constant>mid </Constant></Apply>)")),
               "\"mid \" is not a Value"));
  CHECK(contains(load_error(doc(R"(<Apply function="lessThan"><FieldRef field="o"/><Constant>x</Constant></Apply>)")),
                 "\"x\" is not a Value"));
  CHECK(contains(
      load_error(doc(R"(<Apply function="lessThan"><FieldRef field="o"/><Constant dataType="string"/></Apply>)")),
      "\"\" is not a Value"));
  // In a TransformationDictionary DerivedField.
  CHECK(contains(
      load_error(doc(
          R"(<FieldRef field="d"/>)",
          R"(<TransformationDictionary><DerivedField name="d" optype="categorical" dataType="boolean"><Apply function="greaterThan"><FieldRef field="o"/><Constant>top</Constant></Apply></DerivedField></TransformationDictionary>)")),
      code + "Apply \"greaterThan\" in the TransformationDictionary: \"top\" is not a Value"));
  // A categorical DataField made ordinal by its MiningField (MiningSchema.html,
  // optype: "The attribute value overrides the corresponding value in the
  // DataField"): ordered by the DataField's Values.
  CHECK(contains(load_error(doc(R"(<Apply function="lessThan"><FieldRef field="k"/><Constant>high</Constant></Apply>)",
                                "", " optype=\"ordinal\"")),
                 "\"high\" is not a Value of ordinal field \"k\" (Values \"low\", \"mid\";"));
  // An ordinal DerivedField with Values.
  CHECK(contains(
      load_error(doc(
          R"(<Apply function="lessThan"><FieldRef field="od"/><Constant>c</Constant></Apply>)",
          R"(<TransformationDictionary><DerivedField name="od" optype="ordinal" dataType="string"><Value value="a"/><Value value="b"/><FieldRef field="s"/></DerivedField></TransformationDictionary>)")),
      "\"c\" is not a Value of ordinal field \"od\" (Values \"a\", \"b\";"));
  // Controls that load: a Value; equality and isIn; a missing Constant; an
  // ordinal field without Values (code units, Q6); two fields. (A
  // categorical field, with or without Values, is not ordered at all since
  // P6.22: E-CATEGORICAL-ORDERING, categorical_ordering below.)
  CHECK(load_error(doc(R"(<Apply function="lessThan"><FieldRef field="o"/><Constant>mid</Constant></Apply>)")).empty());
  CHECK(
      load_error(doc(R"(<Apply function="lessThan"><Constant>high</Constant><FieldRef field="o"/></Apply>)")).empty());
  CHECK(load_error(doc(R"(<Apply function="equal"><FieldRef field="o"/><Constant>zzz</Constant></Apply>)")).empty());
  CHECK(load_error(doc(R"(<Apply function="notEqual"><FieldRef field="o"/><Constant>zzz</Constant></Apply>)")).empty());
  CHECK(
      load_error(
          doc(R"(<Apply function="isIn"><FieldRef field="o"/><Constant>zzz</Constant><Constant>low</Constant></Apply>)"))
          .empty());
  CHECK(
      load_error(
          doc(R"(<Apply function="lessThan"><FieldRef field="o"/><Constant dataType="string" missing="true">zzz</Constant></Apply>)"))
          .empty());
  CHECK(load_error(doc(R"(<Apply function="lessThan"><FieldRef field="n"/><Constant>zzz</Constant></Apply>)")).empty());
  CHECK(load_error(doc(R"(<Apply function="lessThan"><FieldRef field="o"/><FieldRef field="n"/></Apply>)")).empty());
  // A string computed per record outside the Values stays indeterminate
  // (missing, P6.3): o against the input of s, which its MiningField makes
  // ordinal (a categorical s is not ordered, P6.22).
  {
    const cpmml::Model model =
        load(doc(R"(<Apply function="lessThan"><FieldRef field="o"/><FieldRef field="s"/></Apply>)", "", "",
                 " optype=\"ordinal\""));
    const auto t = [&](const std::string& o, const std::string& s) {
      cpmml::Input in;
      in["o"] = o;
      in["k"] = std::string("low");
      in["n"] = std::string("a");
      in["s"] = s;
      const auto out = model.evaluate(in).str_outputs();
      const auto it = out.find("t");
      return it == out.end() ? std::string("none") : it->second;
    };
    CHECK(t("low", "mid") == "true" && t("high", "mid") == "false" && t("low", "zzz") == "none");
  }

  // A SimplePredicate, in a tree (BoundPredicates) and in a segment's
  // predicate (the Predicate tree).
  const auto tree = [](const std::string& predicate) {
    return std::string(R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="o" optype="ordinal" dataType="string"><Value value="low"/><Value value="mid"/><Value value="high"/></DataField>
    <DataField name="y" optype="categorical" dataType="string"/>
  </DataDictionary>
  <TreeModel functionName="classification">
    <MiningSchema><MiningField name="o"/><MiningField name="y" usageType="target"/></MiningSchema>
    <Node score="r"><True/><Node score="T">)") +
           predicate + R"(</Node><Node score="F"><True/></Node></Node>
  </TreeModel>
</PMML>)";
  };
  for (const std::string op : {"lessThan", "lessOrEqual", "greaterThan", "greaterOrEqual"})
    CHECK(load_error(tree("<SimplePredicate field=\"o\" operator=\"" + op + "\" value=\"zzz\"/>")) ==
          code + "SimplePredicate field=\"o\" operator=\"" + op +
              "\" in TreeModel: value \"zzz\" is not a Value of ordinal field \"o\" " + basis);
  CHECK(contains(
      load_error(tree(
          R"(<CompoundPredicate booleanOperator="or"><True/><SimplePredicate field="o" operator="lessThan" value="MID"/></CompoundPredicate>)")),
      "value \"MID\" is not a Value"));
  CHECK(load_error(tree(R"(<SimplePredicate field="o" operator="lessThan" value="mid"/>)")).empty());
  CHECK(load_error(tree(R"(<SimplePredicate field="o" operator="equal" value="zzz"/>)")).empty());
  CHECK(
      load_error(
          tree(
              R"(<SimpleSetPredicate field="o" booleanOperator="isIn"><Array type="string">zzz low</Array></SimpleSetPredicate>)"))
          .empty());
  const std::string segment = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="o" optype="ordinal" dataType="string"><Value value="low"/><Value value="mid"/><Value value="high"/></DataField>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <MiningModel functionName="regression">
    <MiningSchema><MiningField name="o"/><MiningField name="y" usageType="target"/></MiningSchema>
    <Segmentation multipleModelMethod="selectFirst">
      <Segment id="1"><SimplePredicate field="o" operator="greaterOrEqual" value="VALUE"/>
        <RegressionModel functionName="regression"><MiningSchema><MiningField name="o"/><MiningField name="y" usageType="target"/></MiningSchema><RegressionTable intercept="1"/></RegressionModel>
      </Segment>
    </Segmentation>
  </MiningModel>
</PMML>)";
  const auto with = [&](const std::string& value) {
    std::string d = segment;
    d.replace(d.find("VALUE"), 5, value);
    return d;
  };
  CHECK(contains(load_error(with("top")),
                 code +
                     "SimplePredicate field=\"o\" operator=\"greaterOrEqual\" in MiningModel: value \"top\" is not a "
                     "Value of ordinal field \"o\""));
  CHECK(load_error(with("mid")).empty());
}

// ---- P6.22: an ordering of a categorical field is a load error -----------
//
// Decided 2026-11-21 (9k). DataDictionary.html: "The fields are separated
// into different types depending on which operations are defined on the
// values; this is defined by the attribute optype. Categorical field values
// can only be tested for equality, while ordinal field values in addition
// have an order defined." So an ordering (lessThan, lessOrEqual,
// greaterThan, greaterOrEqual: a built-in or a SimplePredicate operator)
// with an operand that is a field the model reads as categorical, with or
// without Values, on either side, is E-CATEGORICAL-ORDERING at load, naming
// the comparison, the model and the field. The field is the binding the
// FieldRef resolves to, as for D47: the model's MiningField overrides the
// DataField's optype (MiningSchema.html, optype: "The attribute value
// overrides the corresponding value in the DataField"), a segment's
// MiningField without optype has its parent's, a DerivedField's and an
// OutputField's declared optype count, an OutputField without optype is no
// categorical field; in a TransformationDictionary DerivedField each model
// element that evaluates the DerivedField (the engine's DAG rule) decides by
// its own view of the field (decision (10m): Binder::categorical_in_view, a
// DataField through view_of as P6.6b's category values, a TD DerivedField by
// its optype unless a LocalTransformations DerivedField shadows it). Each refused
// document loads on base 0b8eefb (Q6: the warning W-ORDER-CATEGORICAL, the
// strings ordered by code units). JPMML 1.7.7 refuses the same comparisons
// per record, its first operand only ("Categorical value cannot be used in
// comparison operations", EvaluationException; probed 2026-11-21).
static void categorical_ordering() {
  const auto doc = [](const std::string& expression, const std::string& td = "", const std::string& mining = "",
                      const std::string& outputs = "") {
    return std::string(R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="ci" optype="categorical" dataType="integer"/>
    <DataField name="cs" optype="categorical" dataType="string"><Value value="a"/><Value value="b"/></DataField>
    <DataField name="k" optype="continuous" dataType="integer"/>
    <DataField name="o" optype="ordinal" dataType="string"><Value value="low"/><Value value="high"/></DataField>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>)") +
           td + R"(
  <RegressionModel functionName="regression">
    <MiningSchema>)" +
           (mining.empty() ? std::string(R"(<MiningField name="ci"/><MiningField name="cs"/><MiningField name="k"/>)")
                           : mining) +
           R"(<MiningField name="o"/><MiningField name="y" usageType="target"/></MiningSchema>
    <Output>)" + outputs +
           R"(
      <OutputField name="t" dataType="string" feature="transformedValue">)" +
           expression + R"(</OutputField>
    </Output>
    <RegressionTable intercept="1"/>
  </RegressionModel>
</PMML>)";
  };
  const std::string code = "E-CATEGORICAL-ORDERING: ";
  const auto basis = [](const std::string& field) {
    return "categorical field \"" + field +
           "\" cannot be ordered (DataDictionary.html: \"Categorical field values can only be tested for equality, "
           "while ordinal field values in addition have an order defined\"; P6.22)";
  };
  // Every ordering, the field on the left; the full message.
  for (const std::string f : {"lessThan", "lessOrEqual", "greaterThan", "greaterOrEqual"})
    CHECK(load_error(doc("<Apply function=\"" + f + "\"><FieldRef field=\"ci\"/><Constant>2</Constant></Apply>")) ==
          code + "Apply \"" + f + "\" in RegressionModel: " + basis("ci"));
  // On the right (JPMML 1.7.7 orders it there: it tests its first operand).
  CHECK(load_error(doc(R"(<Apply function="lessThan"><Constant>2</Constant><FieldRef field="ci"/></Apply>)")) ==
        code + "Apply \"lessThan\" in RegressionModel: " + basis("ci"));
  // With Values; against another field; both operands the field.
  CHECK(load_error(doc(R"(<Apply function="greaterThan"><FieldRef field="cs"/><Constant>a</Constant></Apply>)")) ==
        code + "Apply \"greaterThan\" in RegressionModel: " + basis("cs"));
  CHECK(load_error(doc(R"(<Apply function="lessThan"><FieldRef field="k"/><FieldRef field="ci"/></Apply>)")) ==
        code + "Apply \"lessThan\" in RegressionModel: " + basis("ci"));
  CHECK(load_error(doc(R"(<Apply function="lessThan"><FieldRef field="ci"/><FieldRef field="ci"/></Apply>)")) ==
        code + "Apply \"lessThan\" in RegressionModel: " + basis("ci"));
  // A continuous DataField made categorical by its MiningField.
  CHECK(load_error(doc(R"(<Apply function="lessThan"><FieldRef field="k"/><Constant>2</Constant></Apply>)", "",
                       R"(<MiningField name="ci"/><MiningField name="cs"/><MiningField name="k" optype="categorical"/>)")) ==
        code + "Apply \"lessThan\" in RegressionModel: " + basis("k"));
  // A categorical DerivedField (TD or local), and a TD body ordering a
  // categorical DataField.
  const std::string td_d =
      R"(<TransformationDictionary><DerivedField name="d" optype="categorical" dataType="integer"><FieldRef field="k"/></DerivedField></TransformationDictionary>)";
  CHECK(load_error(doc(R"(<Apply function="lessOrEqual"><FieldRef field="d"/><Constant>2</Constant></Apply>)", td_d)) ==
        code + "Apply \"lessOrEqual\" in RegressionModel: " + basis("d"));
  const std::string td_lt =
      R"(<TransformationDictionary><DerivedField name="e" optype="categorical" dataType="boolean"><Apply function="lessThan"><FieldRef field="ci"/><Constant>2</Constant></Apply></DerivedField></TransformationDictionary>)";
  const std::string td_error =
      code + "Apply \"lessThan\" in TransformationDictionary DerivedField \"e\", evaluated by RegressionModel: ";
  CHECK(load_error(doc(R"(<FieldRef field="e"/>)", td_lt)) == td_error + basis("ci"));
  // Decision (10m): the model evaluating the TD DerivedField decides by its
  // view of the DataField. Its MiningField makes ci continuous: it loads and
  // orders ci by value (JPMML 1.7.7 too, probe td_mf_cont: true, false for
  // ci = 1, 3); makes the continuous k categorical: the error; the model has
  // no MiningField of ci (it does not evaluate e, dagbuilder.h): it loads.
  {
    const std::string mining =
        R"(<MiningField name="ci" optype="continuous"/><MiningField name="cs"/><MiningField name="k"/>)";
    CHECK(load_error(doc(R"(<FieldRef field="e"/>)", td_lt, mining)).empty());
    const cpmml::Model model = load(doc(R"(<FieldRef field="e"/>)", td_lt, mining));
    const auto t = [&](int ci) {
      cpmml::Input in;
      in["ci"] = std::to_string(ci);
      in["cs"] = std::string("a");
      in["k"] = std::string("1");
      in["o"] = std::string("low");
      const auto out = model.evaluate(in).str_outputs();
      const auto it = out.find("t");
      return it == out.end() ? std::string("none") : it->second;
    };
    CHECK(t(1) == "true" && t(3) == "false");
  }
  const std::string td_k =
      R"(<TransformationDictionary><DerivedField name="e" optype="categorical" dataType="boolean"><Apply function="lessThan"><FieldRef field="k"/><Constant>2</Constant></Apply></DerivedField></TransformationDictionary>)";
  CHECK(load_error(doc(R"(<FieldRef field="e"/>)", td_k)).empty());
  CHECK(load_error(
            doc(R"(<FieldRef field="e"/>)", td_k,
                R"(<MiningField name="ci"/><MiningField name="cs"/><MiningField name="k" optype="categorical"/>)")) ==
        td_error + basis("k"));
  // P6.38, decision (13v): a model that does not reference e does not
  // instantiate it (FieldScope.html: "DerivedFields from the
  // TransformationDictionary which are not referenced (directly or
  // transitively) in a model are not instantiated in that model element"),
  // so it orders nothing (JPMML 1.7.7 loads and scores it too, probe
  // p6j/p6_22_categorical_ordering/vprobe p5).
  CHECK(
      load_error(doc(R"(<FieldRef field="cs"/>)", td_k,
                     R"(<MiningField name="ci"/><MiningField name="cs"/><MiningField name="k" optype="categorical"/>)"))
          .empty());
  CHECK(load_error(doc(R"(<FieldRef field="cs"/>)", td_lt)).empty());
  CHECK(load_error(doc(R"(<FieldRef field="cs"/>)", td_lt, R"(<MiningField name="cs"/><MiningField name="k"/>)"))
            .empty());
  // The model evaluates the TD DerivedField by the engine's rule (its DAG,
  // core/dagbuilder.h, bind/evaluation_order.h): every input, followed
  // through other DerivedFields, is a MiningField of the model. A model with
  // a MiningField of ci but not of the other input k drops e: no error, also
  // when its Output reads e (no value, B14); with k, the error. The same
  // through another DerivedField, h = FieldRef(k).
  {
    const std::string no_k = R"(<MiningField name="ci"/><MiningField name="cs"/>)";
    const std::string td_two =
        R"(<TransformationDictionary><DerivedField name="e" optype="categorical" dataType="boolean"><Apply function="lessThan"><FieldRef field="ci"/><FieldRef field="k"/></Apply></DerivedField></TransformationDictionary>)";
    const std::string td_chain =
        R"(<TransformationDictionary><DerivedField name="h" optype="continuous" dataType="integer"><FieldRef field="k"/></DerivedField><DerivedField name="e" optype="categorical" dataType="boolean"><Apply function="lessThan"><FieldRef field="ci"/><FieldRef field="h"/></Apply></DerivedField></TransformationDictionary>)";
    for (const std::string& t : {td_two, td_chain}) {
      CHECK(load_error(doc(R"(<FieldRef field="cs"/>)", t, no_k)).empty());
      CHECK(load_error(doc(R"(<FieldRef field="e"/>)", t, no_k)).empty());
      CHECK(load_error(doc(R"(<FieldRef field="e"/>)", t)) == td_error + basis("ci"));
      CHECK(load_error(doc(R"(<FieldRef field="cs"/>)", t)).empty());  // P6.38: e is not referenced
    }
    const cpmml::Model model = load(doc(R"(<FieldRef field="e"/>)", td_chain, no_k));
    cpmml::Input in;
    in["ci"] = std::string("1");
    in["cs"] = std::string("a");
    in["k"] = std::string("5");
    in["o"] = std::string("low");
    CHECK(model.evaluate(in).str_outputs().count("t") == 0);
    // A LocalTransformations DerivedField e shadows the TD's: the model
    // evaluates its own e, not the ordering.
    const std::string table = R"(<RegressionTable intercept="1"/>)";
    std::string local = doc(R"(<FieldRef field="e"/>)", td_lt);
    local.replace(local.find(table), table.size(),
                  R"(<LocalTransformations><DerivedField name="e" optype="categorical" dataType="boolean"><Constant dataType="boolean">true</Constant></DerivedField></LocalTransformations>)" + table);
    CHECK(load_error(local).empty());
  }
  // A TD DerivedField operand is read in the evaluating model's view too.
  // f = FieldRef(k), categorical, and e = lessThan(FieldRef f, 2): a model
  // without a MiningField of k drops f and so e, and loads (base c838421 and
  // JPMML 1.7.7 score it, fixture fix_compare_categorical_td_operand_not_mining);
  // with k it evaluates e: the error.
  {
    const std::string td_f =
        R"(<TransformationDictionary><DerivedField name="f" optype="categorical" dataType="integer"><FieldRef field="k"/></DerivedField><DerivedField name="e" optype="categorical" dataType="boolean"><Apply function="lessThan"><FieldRef field="f"/><Constant>2</Constant></Apply></DerivedField></TransformationDictionary>)";
    const std::string no_k = R"(<MiningField name="ci"/><MiningField name="cs"/>)";
    CHECK(load_error(doc(R"(<FieldRef field="cs"/>)", td_f, no_k)).empty());
    CHECK(load_error(doc(R"(<FieldRef field="e"/>)", td_f, no_k)).empty());
    CHECK(load_error(doc(R"(<FieldRef field="e"/>)", td_f)) == td_error + basis("f"));
    CHECK(load_error(doc(R"(<FieldRef field="cs"/>)", td_f)).empty());  // P6.38: e is not referenced
  }
  // A LocalTransformations DerivedField f of the model shadows the TD's f:
  // the model computes its own f into the slot e reads, so its optype
  // decides. TD f categorical, local f ordinal, ci made ordinal by its
  // MiningField: loads and orders (JPMML 1.7.7 too, fixture
  // fix_compare_categorical_td_operand_shadowed); TD f continuous, local f
  // categorical: the error.
  {
    const auto shadowed = [&](const std::string& td_optype, const std::string& local_optype) {
      const std::string td =
          R"(<TransformationDictionary><DerivedField name="f" optype=")" + td_optype +
          R"(" dataType="integer"><FieldRef field="k"/></DerivedField><DerivedField name="e" optype="categorical" dataType="boolean"><Apply function="lessThan"><FieldRef field="ci"/><FieldRef field="f"/></Apply></DerivedField></TransformationDictionary>)";
      std::string d = doc(R"(<FieldRef field="e"/>)", td,
                          R"(<MiningField name="ci" optype="ordinal"/><MiningField name="cs"/><MiningField name="k"/>)");
      const std::string table = R"(<RegressionTable intercept="1"/>)";
      d.replace(d.find(table), table.size(),
                R"(<LocalTransformations><DerivedField name="f" optype=")" + local_optype +
                    R"(" dataType="integer"><Constant dataType="integer">2</Constant></DerivedField></LocalTransformations>)" +
                    table);
      return d;
    };
    CHECK(load_error(shadowed("categorical", "ordinal")).empty());
    const cpmml::Model model = load(shadowed("categorical", "ordinal"));
    const auto t = [&](int ci) {
      cpmml::Input in;
      in["ci"] = std::to_string(ci);
      in["cs"] = std::string("a");
      in["k"] = std::string("7");
      in["o"] = std::string("low");
      const auto out = model.evaluate(in).str_outputs();
      const auto it = out.find("t");
      return it == out.end() ? std::string("none") : it->second;
    };
    CHECK(t(1) == "true" && t(3) == "false");
    CHECK(load_error(shadowed("continuous", "categorical")) == td_error + basis("f"));
  }
  // An OutputField declared categorical; one without optype is not.
  CHECK(load_error(doc(R"(<Apply function="greaterOrEqual"><FieldRef field="q"/><Constant>2</Constant></Apply>)", "",
                       "",
                       R"(<OutputField name="q" optype="categorical" dataType="integer" feature="transformedValue"><FieldRef field="k"/></OutputField>)")) ==
        code + "Apply \"greaterOrEqual\" in RegressionModel: " + basis("q"));
  CHECK(load_error(doc(R"(<Apply function="greaterOrEqual"><FieldRef field="q"/><Constant>2</Constant></Apply>)", "",
                       "",
                       R"(<OutputField name="q" dataType="integer" feature="transformedValue"><FieldRef field="ci"/></OutputField>)"))
            .empty());
  // Controls that load: equality and isIn; an expression of the field (no
  // field operand); the field made ordinal or continuous by its MiningField;
  // an ordinal field.
  CHECK(load_error(doc(R"(<Apply function="equal"><FieldRef field="ci"/><Constant>2</Constant></Apply>)")).empty());
  CHECK(load_error(doc(R"(<Apply function="notEqual"><FieldRef field="cs"/><Constant>a</Constant></Apply>)")).empty());
  CHECK(load_error(doc(R"(<Apply function="isIn"><FieldRef field="ci"/><Constant>2</Constant></Apply>)")).empty());
  CHECK(load_error(doc(
                       R"(<Apply function="lessThan"><Apply function="+"><FieldRef field="ci"/><Constant>0</Constant></Apply><Constant>2</Constant></Apply>)"))
            .empty());
  CHECK(load_error(doc(R"(<Apply function="lessThan"><FieldRef field="o"/><Constant>high</Constant></Apply>)")).empty());
  {
    const std::string mining =
        R"(<MiningField name="ci" optype="ordinal"/><MiningField name="cs"/><MiningField name="k"/>)";
    CHECK(load_error(doc(R"(<Apply function="lessThan"><FieldRef field="ci"/><Constant>2</Constant></Apply>)", "",
                         mining))
              .empty());
    const cpmml::Model model =
        load(doc(R"(<Apply function="lessThan"><FieldRef field="ci"/><Constant>2</Constant></Apply>)", "", mining));
    const auto t = [&](int ci) {
      cpmml::Input in;
      in["ci"] = std::to_string(ci);
      in["cs"] = std::string("a");
      in["k"] = std::string("1");
      in["o"] = std::string("low");
      const auto out = model.evaluate(in).str_outputs();
      const auto it = out.find("t");
      return it == out.end() ? std::string("none") : it->second;
    };
    CHECK(t(1) == "true" && t(3) == "false");
  }
  CHECK(load_error(doc(R"(<Apply function="lessThan"><FieldRef field="ci"/><Constant>2</Constant></Apply>)", "",
                       R"(<MiningField name="ci" optype="continuous"/><MiningField name="cs"/><MiningField name="k"/>)"))
            .empty());

  // A SimplePredicate: in a tree (BoundPredicates), in a segment's tree and
  // in a Segment's own predicate (the Predicate tree).
  const auto tree = [](const std::string& predicate, const std::string& c_optype = "categorical",
                       const std::string& mining_c = "") {
    return std::string(R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="c" optype=")") +
           c_optype + R"(" dataType="integer"/>
    <DataField name="y" optype="categorical" dataType="string"/>
  </DataDictionary>
  <TreeModel functionName="classification">
    <MiningSchema><MiningField name="c")" +
           mining_c + R"(/><MiningField name="y" usageType="target"/></MiningSchema>
    <Node score="r"><True/><Node score="T">)" +
           predicate + R"(</Node><Node score="F"><True/></Node></Node>
  </TreeModel>
</PMML>)";
  };
  for (const std::string op : {"lessThan", "lessOrEqual", "greaterThan", "greaterOrEqual"})
    CHECK(load_error(tree("<SimplePredicate field=\"c\" operator=\"" + op + "\" value=\"2\"/>")) ==
          code + "SimplePredicate field=\"c\" operator=\"" + op + "\" in TreeModel: " + basis("c"));
  CHECK(contains(load_error(tree(R"(<SimplePredicate field="c" operator="lessThan" value="2"/>)", "continuous",
                                 " optype=\"categorical\"")),
                 code + "SimplePredicate field=\"c\" operator=\"lessThan\" in TreeModel: " + basis("c")));
  // An ordinal DataField made categorical by its MiningField (the old
  // fix_compare_mining_optype p, which was ordered by code units).
  CHECK(contains(load_error(tree(R"(<SimplePredicate field="c" operator="lessThan" value="2"/>)", "ordinal",
                                 " optype=\"categorical\"")),
                 code + "SimplePredicate field=\"c\" operator=\"lessThan\" in TreeModel: " + basis("c")));
  CHECK(load_error(tree(R"(<SimplePredicate field="c" operator="equal" value="2"/>)")).empty());
  CHECK(load_error(tree(R"(<SimplePredicate field="c" operator="notEqual" value="2"/>)")).empty());
  CHECK(load_error(tree(R"(<SimplePredicate field="c" operator="isMissing"/>)")).empty());
  CHECK(load_error(tree(R"(<SimplePredicate field="c" operator="lessThan" value="2"/>)", "categorical",
                        " optype=\"ordinal\""))
            .empty());
  {
    const cpmml::Model model =
        load(tree(R"(<SimplePredicate field="c" operator="greaterThan" value="2"/>)", "categorical",
                  " optype=\"continuous\""));
    const auto t = [&](const std::string& c) {
      cpmml::Input in;
      in["c"] = c;
      return model.evaluate(in).as_string();
    };
    CHECK(t("1") == "F" && t("3") == "T");
  }

  const auto mining_model = [](const std::string& parent_c, const std::string& segment_c,
                               const std::string& segment_predicate, const std::string& node_predicate) {
    return std::string(R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="c" optype="continuous" dataType="integer"/>
    <DataField name="y" optype="categorical" dataType="string"/>
  </DataDictionary>
  <MiningModel functionName="classification">
    <MiningSchema><MiningField name="c")") +
           parent_c + R"(/><MiningField name="y" usageType="target"/></MiningSchema>
    <Segmentation multipleModelMethod="selectFirst"><Segment id="s1">)" +
           segment_predicate + R"(
      <TreeModel functionName="classification">
        <MiningSchema><MiningField name="c")" +
           segment_c + R"(/><MiningField name="y" usageType="target"/></MiningSchema>
        <Node score="r"><True/><Node score="T">)" +
           node_predicate + R"(</Node><Node score="F"><True/></Node></Node>
      </TreeModel></Segment></Segmentation>
  </MiningModel>
</PMML>)";
  };
  const std::string lt2 = R"(<SimplePredicate field="c" operator="lessThan" value="2"/>)";
  // The segment's MiningField without optype has the parent's categorical.
  CHECK(contains(load_error(mining_model(" optype=\"categorical\"", "", "<True/>", lt2)),
                 code + "SimplePredicate field=\"c\" operator=\"lessThan\" in MiningModel > Segment \"s1\" > "
                        "TreeModel: " +
                     basis("c")));
  // The Segment's own predicate reads the parent's MiningField.
  CHECK(contains(load_error(mining_model(" optype=\"categorical\"", " optype=\"continuous\"", lt2, "<True/>")),
                 code + "SimplePredicate field=\"c\" operator=\"lessThan\" in MiningModel: " + basis("c")));
  // The segment's MiningField makes it categorical, or continuous again.
  CHECK(contains(load_error(mining_model("", " optype=\"categorical\"", "<True/>", lt2)),
                 code + "SimplePredicate field=\"c\" operator=\"lessThan\" in MiningModel > Segment \"s1\""));
  CHECK(load_error(mining_model(" optype=\"categorical\"", " optype=\"continuous\"", "<True/>", lt2)).empty());

  // Decision (10m), a TransformationDictionary DerivedField in a MiningModel:
  // every model element that references it (P6.38, decision (13v)) and has
  // a MiningField of the field evaluates it, each by its own view (a
  // segment's MiningField without optype has its parent's).
  const auto td_model = [](const std::string& c_optype, const std::string& parent_c, const std::string& segment_c) {
    return std::string(R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="c" optype=")") +
           c_optype + R"(" dataType="integer"/>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <TransformationDictionary><DerivedField name="d" optype="categorical" dataType="boolean"><Apply function="lessThan"><FieldRef field="c"/><Constant>2</Constant></Apply></DerivedField></TransformationDictionary>
  <MiningModel functionName="regression">
    <MiningSchema><MiningField name="c")" +
           parent_c + R"(/><MiningField name="y" usageType="target"/></MiningSchema>
    <Output><OutputField name="o" dataType="string" feature="transformedValue"><FieldRef field="d"/></OutputField></Output>
    <Segmentation multipleModelMethod="selectFirst"><Segment id="s1"><True/>
      <RegressionModel functionName="regression">
        <MiningSchema><MiningField name="c")" +
           segment_c + R"(/><MiningField name="y" usageType="target"/></MiningSchema>
        <RegressionTable intercept="1"><NumericPredictor name="c" coefficient="1"/></RegressionTable>
      </RegressionModel></Segment></Segmentation>
  </MiningModel>
</PMML>)";
  };
  const std::string td_at = code + "Apply \"lessThan\" in TransformationDictionary DerivedField \"d\", evaluated by ";
  // The parent makes c continuous and the segment inherits it: loads (JPMML
  // 1.7.7, probe td_seg_inh_cont, orders it: true, false, false for c = 1,
  // 2, 3), and scores as JPMML.
  CHECK(load_error(td_model("categorical", " optype=\"continuous\"", "")).empty());
  {
    const cpmml::Model model = load(td_model("categorical", " optype=\"continuous\"", ""));
    const auto o = [&](const std::string& c) {
      cpmml::Input in;
      in["c"] = c;
      const auto out = model.evaluate(in).str_outputs();
      const auto it = out.find("o");
      return it == out.end() ? std::string("none") : it->second;
    };
    CHECK(o("1") == "true" && o("2") == "false" && o("3") == "false");
  }
  // The parent makes c categorical, the segment inherits it (the parent is
  // the first model to fail; JPMML refuses, td_seg_inh_cat).
  CHECK(load_error(td_model("continuous", " optype=\"categorical\"", "")) ==
        td_at + "MiningModel: " + basis("c"));
  // The segment's own MiningField makes c categorical, but only the
  // parent's Output reads d: P6.38, decision (13v), the segment does not
  // reference d, so does not instantiate it, and the parent orders c as it
  // reads it, continuous (JPMML 1.7.7 alike, td_seg_ovr_cat: true, false,
  // false for c = 1, 2, 3; before P6.38 the segment's load failed, D79).
  {
    const std::string doc = td_model("categorical", " optype=\"continuous\"", " optype=\"categorical\"");
    CHECK(load_error(doc).empty());
    const cpmml::Model model = load(doc);
    const auto o = [&](const std::string& c) {
      cpmml::Input in;
      in["c"] = c;
      const auto out = model.evaluate(in).str_outputs();
      const auto it = out.find("o");
      return it == out.end() ? std::string("none") : it->second;
    };
    CHECK(o("1") == "true" && o("2") == "false" && o("3") == "false");
  }
  // The segment makes c continuous under a categorical parent: the parent
  // fails (JPMML refuses, td_seg_ovr_cont).
  CHECK(load_error(td_model("continuous", " optype=\"categorical\"", " optype=\"continuous\"")) ==
        td_at + "MiningModel: " + basis("c"));
  // A categorical DataField c, a parent MiningField without optype, the
  // segment's MiningField optype="continuous", and d read only by the
  // segment's Output: P6.38, decision (13v), only the segment references d,
  // and its MiningSchema lists c, so d is the segment's, ordered in its
  // continuous view (JPMML 1.7.7 alike, od = true, false for c = 1, 3; probe
  // p6j/p6_22_categorical_ordering/probe/seg_cont.pmml). Before P6.38 the
  // parent's DAG evaluated d with its categorical view and the load failed.
  {
    std::string doc = td_model("categorical", "", " optype=\"continuous\"");
    const std::string parent_output =
        R"(<Output><OutputField name="o" dataType="string" feature="transformedValue"><FieldRef field="d"/></OutputField></Output>)";
    doc.erase(doc.find(parent_output), parent_output.size());
    const std::string table = R"(<RegressionTable intercept="1">)";
    doc.insert(doc.find(table),
               R"(<Output><OutputField name="od" optype="categorical" dataType="boolean" feature="transformedValue"><FieldRef field="d"/></OutputField></Output>)");
    CHECK(load_error(doc).empty());
    const cpmml::Model model = load(doc);
    const auto od = [&](const std::string& c) {  // a boolean OutputField: 1.0 or 0.0
      cpmml::Input in;
      in["c"] = c;
      const auto out = model.evaluate(in).num_outputs();
      const auto it = out.find("od");
      return it == out.end() ? -1.0 : it->second;
    };
    CHECK(od("1") == 1.0 && od("3") == 0.0);
    // The parent's Output reads d too: the parent instantiates it, in its
    // categorical view, the error.
    const std::string parent_ms = R"(<MiningField name="y" usageType="target"/></MiningSchema>)";
    std::string both = doc;
    both.insert(
        both.find(parent_ms) + parent_ms.size(),
        R"(<Output><OutputField name="o" dataType="string" feature="transformedValue"><FieldRef field="d"/></OutputField></Output>)");
    CHECK(load_error(both) == td_at + "MiningModel: " + basis("c"));
  }

  // A model whose view differs from the TD's for a category read (s made
  // ordinal, the Constant "a " with a trailing blank) builds d again in its
  // view (TransformationDictionary::read_categories_in); without a
  // MiningField of c it does not evaluate d, so the ordering of c is no error
  // there either (base 0b8eefb and JPMML 1.7.7 score py = 2, 3, probe
  // rb_nomf); with a MiningField of c it is.
  const auto rebuild = [](const std::string& mining_c) {
    return std::string(R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="s" optype="categorical" dataType="string"/>
    <DataField name="c" optype="categorical" dataType="integer"/>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <TransformationDictionary><DerivedField name="d" optype="categorical" dataType="boolean"><Apply function="and"><Apply function="equal"><FieldRef field="s"/><Constant dataType="string">a </Constant></Apply><Apply function="lessThan"><FieldRef field="c"/><Constant>2</Constant></Apply></Apply></DerivedField></TransformationDictionary>
  <RegressionModel functionName="regression">
    <MiningSchema><MiningField name="s" optype="ordinal"/>)") +
           mining_c + R"(<MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>
    <Output><OutputField name="py" optype="continuous" dataType="double" feature="predictedValue"/></Output>
    <RegressionTable intercept="1"><NumericPredictor name="x" coefficient="1"/></RegressionTable>
  </RegressionModel>
</PMML>)";
  };
  CHECK(load_error(rebuild("")).empty());
  {
    const cpmml::Model model = load(rebuild(""));
    const auto py = [&](const std::string& s, const std::string& x) {
      cpmml::Input in;
      in["s"] = s;
      in["x"] = x;
      return model.evaluate(in).as_double();
    };
    CHECK(py("a", "1") == 2.0 && py("b", "2") == 3.0);
  }
  // With a MiningField of c the model can instantiate d, but references it
  // nowhere (P6.38): it loads; an OutputField reading d makes it
  // instantiate d, the error.
  CHECK(load_error(rebuild(R"(<MiningField name="c"/>)")).empty());
  {
    std::string doc = rebuild(R"(<MiningField name="c"/>)");
    const std::string py = R"(feature="predictedValue"/>)";
    doc.insert(
        doc.find(py) + py.size(),
        R"(<OutputField name="od" dataType="string" feature="transformedValue"><FieldRef field="d"/></OutputField>)");
    CHECK(load_error(doc) == td_at + "RegressionModel: " + basis("c"));
  }
}

// ---- B95: a DerivedField over a dropped DerivedField is dropped -------------
//
// Found by P6.22 (decision (10m), whose ordering check shares the engine's
// rule for the DerivedFields a model evaluates, bind/evaluation_order.h).
// The engine drops a DerivedField an input of which, followed through other
// DerivedFields, its MiningSchema does not list (B14, open, P7b.3). Before
// P6.22 core/dagbuilder.h kept a DerivedField whose DerivedField input was
// dropped while it recursed into it, so the outcome followed the dictionary's
// iteration order (an unordered_map's): with f = FieldRef(x), x not in the
// MiningSchema, and d = FieldRef(f, mapMissingTo 7), the base build gives
// o = d the value 7 when f is written before d and none when d is written
// first (libc++, probe p6h/p6_22_categorical_ordering/quirk r1, r2). One rule now: d is dropped in either order. (JPMML 1.7.7 refuses
// both documents: 'Field "x" is not defined'; the spec makes them invalid,
// FieldScope.html: TD DerivedFields instantiated in a model element "can only
// reference: MiningFields from the MiningSchema of that model element".)
static void dag_dropped_input_order() {
  const auto doc = [](bool d_first) {
    const std::string f = R"(<DerivedField name="f" optype="continuous" dataType="double"><FieldRef field="x"/></DerivedField>)";
    const std::string d =
        R"(<DerivedField name="d" optype="continuous" dataType="double"><FieldRef field="f" mapMissingTo="7"/></DerivedField>)";
    return std::string(R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="c" optype="continuous" dataType="double"/>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <TransformationDictionary>)") +
           (d_first ? d + f : f + d) + R"(</TransformationDictionary>
  <RegressionModel functionName="regression">
    <MiningSchema><MiningField name="c"/><MiningField name="y" usageType="target"/></MiningSchema>
    <Output><OutputField name="o" optype="continuous" dataType="double" feature="transformedValue"><FieldRef field="d"/></OutputField></Output>
    <RegressionTable intercept="1"><NumericPredictor name="c" coefficient="1"/></RegressionTable>
  </RegressionModel>
</PMML>)";
  };
  for (const bool d_first : {true, false}) {
    const cpmml::Model model = load(doc(d_first));
    cpmml::Input in;
    in["c"] = std::string("1");
    const cpmml::Result result = model.evaluate(in);
    CHECK(result.num_outputs().count("o") == 0 && result.str_outputs().count("o") == 0);
  }
}

// ---- P6.38 (B107): a DerivedField is instantiated only where it is referenced
//
// FieldScope.html: "A DerivedField from the TransformationDictionary is
// instantiated in a model element when it is referenced in the model element,
// either directly or transitively through other DerivedFields"; "DerivedFields
// from the TransformationDictionary which are not referenced (directly or
// transitively) in a model are not instantiated in that model element".
// Decision (13v) reads a LocalTransformations DerivedField the same way. Base
// f0f3181 evaluated every DerivedField whose inputs the MiningSchema lists, for
// every record: d = FieldRef(s), a double over a string s, failed the record
// s = "abc" although nothing read d, and an ordering of a categorical field in an unreferenced local
// DerivedField failed the load. JPMML 1.7.7 scores both (probes
// p6k/p6_38_td_referenced_only/probe td_unref_fail, lt_unref_fail, nest_unref,
// nest_lt_unref, their cast_ versions; p6j/p6_22_categorical_ordering/vprobe
// p4).
static void derived_referenced_only() {
  const auto doc = [](const std::string& td, const std::string& model) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="s" optype="categorical" dataType="string"/>
    <DataField name="c" optype="categorical" dataType="integer"/>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>)" +
           td + model + "</PMML>";
  };
  const std::string ms =
      R"(<MiningSchema><MiningField name="s"/><MiningField name="c"/><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>)";
  // d, a double over the string s: "abc" is no xsd:double literal, an
  // invalid record where d is evaluated (D42, Q2).
  const std::string fail =
      R"(<DerivedField name="d" optype="continuous" dataType="double"><FieldRef field="s"/></DerivedField>)";
  const std::string table =
      R"(<RegressionTable intercept="1"><NumericPredictor name="x" coefficient="1"/></RegressionTable>)";
  const std::string od =
      R"(<Output><OutputField name="od" optype="continuous" dataType="double" feature="transformedValue"><FieldRef field="d"/></OutputField></Output>)";
  const auto regression = [&](const std::string& content) {
    return R"(<RegressionModel functionName="regression">)" + ms + content + table + "</RegressionModel>";
  };
  const auto nested = [&](const std::string& outer_lt, const std::string& inner) {
    return R"(<MiningModel functionName="regression">)" + ms + outer_lt +
           R"(<Segmentation multipleModelMethod="selectFirst"><Segment id="out"><True/><MiningModel functionName="regression">)" +
           ms + R"(<Segmentation multipleModelMethod="selectFirst">)" + inner +
           "</Segmentation></MiningModel></Segment></Segmentation></MiningModel>";
  };
  const std::string td_fail = "<TransformationDictionary>" + fail + "</TransformationDictionary>";
  const std::string lt_fail = "<LocalTransformations>" + fail + "</LocalTransformations>";
  // y for s = "abc", x = 1: 2 when d is not instantiated, an error when it is.
  const auto score = [&](const std::string& document) {
    const cpmml::Model model = load(document);
    cpmml::Input in;
    in["s"] = std::string("abc");
    in["c"] = std::string("1");
    in["x"] = std::string("1");
    try {
      return std::to_string(model.evaluate(in).as_double());
    } catch (const cpmml::InvalidValueException&) {
      return std::string("invalid");  // Q2: "abc" is no double
    }
  };
  const std::string two = std::to_string(2.0);
  // Unreferenced: a TD field, a local, a TD field read only by an
  // unreferenced one (b = FieldRef d), under nested MiningModels, a local of
  // the outer MiningModel.
  CHECK(score(doc(td_fail, regression(""))) == two);
  CHECK(score(doc("", regression(lt_fail))) == two);
  const std::string td_chain =
      "<TransformationDictionary>" + fail +
      R"(<DerivedField name="b" optype="continuous" dataType="double"><FieldRef field="d"/></DerivedField></TransformationDictionary>)";
  CHECK(score(doc(td_chain, regression(""))) == two);
  const std::string inner = R"(<Segment id="in"><True/>)" + regression("") + "</Segment>";
  CHECK(score(doc(td_fail, nested("", inner))) == two);
  CHECK(score(doc("", nested(lt_fail, inner))) == two);
  // Referenced: an OutputField, a NumericPredictor, through b, the innermost
  // segment's Output or predicate, the inner segment's MiningField of the
  // outer MiningModel's local (FieldScope.html: "For sub-models, their
  // MiningSchema can refer to any fields defined within the parent model's
  // scope"). JPMML 1.7.7 fails each record (probes td_ref_fail,
  // td_ref_numpred, td_trans_ref, nest_ref_out, nest_ref_pred, nest_lt_ref_ms).
  CHECK(score(doc(td_fail, regression(od))) == "invalid");
  CHECK(score(doc("", regression(od + lt_fail))) == "invalid");
  CHECK(
      score(doc(
          td_fail,
          R"(<RegressionModel functionName="regression">)" + ms +
              R"(<RegressionTable intercept="1"><NumericPredictor name="d" coefficient="1"/></RegressionTable></RegressionModel>)")) ==
      "invalid");
  CHECK(
      score(doc(
          td_chain,
          regression(
              R"(<Output><OutputField name="ob" optype="continuous" dataType="double" feature="transformedValue"><FieldRef field="b"/></OutputField></Output>)"))) ==
      "invalid");
  CHECK(score(doc(td_fail, nested("", R"(<Segment id="in"><True/>)" + regression(od) + "</Segment>"))) == "invalid");
  CHECK(score(doc(td_fail,
                  nested("", R"(<Segment id="in"><SimplePredicate field="d" operator="greaterThan" value="0"/>)" +
                                 regression("") + "</Segment>"))) == "invalid");
  CHECK(
      score(doc(
          "",
          R"(<MiningModel functionName="regression">)" + ms + lt_fail +
              R"(<Segmentation multipleModelMethod="selectFirst"><Segment id="in"><True/><RegressionModel functionName="regression"><MiningSchema><MiningField name="d"/><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema><RegressionTable intercept="1"><NumericPredictor name="d" coefficient="1"/></RegressionTable></RegressionModel></Segment></Segmentation></MiningModel>)")) ==
      "invalid");

  // An ordering of the categorical c in a LocalTransformations DerivedField:
  // the load error of D78 only where a model element instantiates it.
  // Unreferenced, c not mined (JPMML 1.7.7 scores y = 1, probe vprobe p4)
  // or mined: loads.
  const std::string lt_order =
      R"(<LocalTransformations><DerivedField name="e" optype="categorical" dataType="boolean"><Apply function="lessThan"><FieldRef field="c"/><Constant>2</Constant></Apply></DerivedField></LocalTransformations>)";
  const std::string ms_no_c =
      R"(<MiningSchema><MiningField name="s"/><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>)";
  const auto local_model = [&](const std::string& mining, const std::string& content) {
    return R"(<RegressionModel functionName="regression">)" + mining + content + table + "</RegressionModel>";
  };
  const std::string oe =
      R"(<Output><OutputField name="oe" dataType="boolean" feature="transformedValue"><FieldRef field="e"/></OutputField></Output>)";
  CHECK(load_error(doc("", local_model(ms_no_c, lt_order))).empty());
  CHECK(load_error(doc("", local_model(ms, lt_order))).empty());
  // Referenced, c not mined: the model drops e (B14), no ordering.
  CHECK(load_error(doc("", local_model(ms_no_c, oe + lt_order))).empty());
  // Referenced, c mined: the error, by the model's view of c.
  const std::string error =
      "E-CATEGORICAL-ORDERING: Apply \"lessThan\" in RegressionModel: categorical field \"c\" cannot be ordered "
      "(DataDictionary.html: \"Categorical field values can only be tested for equality, while ordinal field values "
      "in addition have an order defined\"; P6.22)";
  CHECK(load_error(doc("", local_model(ms, oe + lt_order))) == error);
  // Through another local: g = FieldRef(e) referenced.
  const std::string lt_order_g =
      lt_order.substr(0, lt_order.size() - std::string("</LocalTransformations>").size()) +
      R"(<DerivedField name="g" optype="categorical" dataType="boolean"><FieldRef field="e"/></DerivedField></LocalTransformations>)";
  CHECK(load_error(doc("", local_model(ms, lt_order_g))).empty());
  CHECK(
      load_error(
          doc("",
              local_model(
                  ms,
                  R"(<Output><OutputField name="og" dataType="boolean" feature="transformedValue"><FieldRef field="g"/></OutputField></Output>)" +
                      lt_order_g)))
          .rfind("E-CATEGORICAL-ORDERING: Apply \"lessThan\" in RegressionModel", 0) == 0);
  // A local of a MiningModel read only by its segment (through the
  // segment's own reference, its inputs mined there): instantiated in the
  // segment, the error; read by no segment: loads.
  const auto mm = [&](const std::string& segment_content) {
    return R"(<MiningModel functionName="regression">)" + ms + lt_order +
           R"(<Segmentation multipleModelMethod="selectFirst"><Segment id="s1"><True/>)" +
           local_model(ms, segment_content) + "</Segment></Segmentation></MiningModel>";
  };
  CHECK(load_error(doc("", mm(""))).empty());
  CHECK(contains(load_error(doc("", mm(oe))), "E-CATEGORICAL-ORDERING: Apply \"lessThan\" in MiningModel: "));

  // What a segment needs from its MiningModel (bind/evaluation_order.h
  // segment_needs). r = 2x, in the TransformationDictionary; the MiningModel
  // mines x.
  const auto chain = [](const std::string& segment_mining, const std::string& segment_body,
                        const std::string& parent_c = "", const std::string& td = "") {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="c" optype="categorical" dataType="double"/>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <TransformationDictionary>)" +
           (td.empty()
                ? std::string(
                      R"(<DerivedField name="r" optype="continuous" dataType="double"><Apply function="*"><FieldRef field="x"/><Constant dataType="double">2</Constant></Apply></DerivedField>)")
                : td) +
           R"(</TransformationDictionary>
  <MiningModel functionName="regression">
    <MiningSchema><MiningField name="x"/>)" +
           parent_c + R"(<MiningField name="y" usageType="target"/></MiningSchema>
    <Segmentation multipleModelMethod="selectFirst"><Segment id="1"><True/>
      <RegressionModel functionName="regression">
        <MiningSchema>)" +
           segment_mining + R"(<MiningField name="y" usageType="target"/></MiningSchema>)" + segment_body + R"(
      </RegressionModel></Segment></Segmentation>
  </MiningModel>
</PMML>)";
  };
  const auto y_of = [](const std::string& document, const std::string& x) {
    const cpmml::Model model = load(document);
    cpmml::Input in;
    in["x"] = x;
    return model.evaluate(in).as_double();
  };
  const std::string predict_r =
      R"(<RegressionTable intercept="1"><NumericPredictor name="r" coefficient="1"/></RegressionTable>)";
  // The segment reads r without a MiningField of x, so it cannot instantiate
  // it: it reads the MiningModel's (Q3's implicit pass-through), which the
  // MiningModel instantiates for it. y = 1 + 2x (JPMML 1.7.7: 3, 7 for x = 1,
  // 3, probe p6k/p6_38_td_referenced_only/probe/q3_seg).
  CHECK(y_of(chain("", predict_r), "1") == 3.0 && y_of(chain("", predict_r), "3") == 7.0);
  // The segment lists r in its MiningSchema: the MiningModel's r, the
  // gatekeeper (base f0f3181 alike; JPMML 1.7.7 refuses every segment
  // MiningField of a TD DerivedField, 'Field "r" is not defined', probe
  // ms_td).
  CHECK(y_of(chain(R"(<MiningField name="r"/>)", predict_r), "1") == 3.0);
  // The segment lists d = lessThan(c, 2) in its MiningSchema and reads c as
  // categorical, the MiningModel as continuous: d is the MiningModel's,
  // ordered in its view, and loads (base f0f3181 instantiated d in the
  // segment too and refused it; probe ms_view).
  {
    const std::string td_d =
        R"(<DerivedField name="d" optype="categorical" dataType="boolean"><Apply function="lessThan"><FieldRef field="c"/><Constant dataType="double">2</Constant></Apply></DerivedField>)";
    const std::string document = chain(
        R"(<MiningField name="c" optype="categorical"/><MiningField name="d"/>)",
        R"(<Output><OutputField name="od" optype="categorical" dataType="boolean" feature="transformedValue"><FieldRef field="d"/></OutputField></Output><RegressionTable intercept="1"/>)",
        R"(<MiningField name="c" optype="continuous"/>)", td_d);
    CHECK(load_error(document).empty());
    const cpmml::Model model = load(document);
    const auto od = [&](const std::string& c) {
      cpmml::Input in;
      in["x"] = std::string("1");
      in["c"] = c;
      const auto out = model.evaluate(in).num_outputs();
      const auto it = out.find("od");
      return it == out.end() ? -1.0 : it->second;
    };
    CHECK(od("1") == 1.0 && od("3") == 0.0);
  }

  // An AssociationModel Item without a field is read in cPMML's binary
  // encoding: the field its value names, active when non-zero
  // (associationmodel.h build_active_items), a reference to that field. b2 =
  // 2 * bread is the antecedent's item, butter the consequent's: R1 fires
  // for bread = 1, butter = 0 (recommendation), not for bread = 0.
  {
    const std::string document = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="bread" optype="continuous" dataType="integer"/>
    <DataField name="butter" optype="continuous" dataType="integer"/>
  </DataDictionary>
  <TransformationDictionary><DerivedField name="b2" optype="continuous" dataType="integer"><Apply function="*"><FieldRef field="bread"/><Constant dataType="integer">2</Constant></Apply></DerivedField></TransformationDictionary>
  <AssociationModel functionName="associationRules" numberOfTransactions="10" minimumSupport="0.1" minimumConfidence="0.1" numberOfItems="2" numberOfItemsets="2" numberOfRules="1">
    <MiningSchema><MiningField name="bread"/><MiningField name="butter"/></MiningSchema>
    <Output><OutputField name="rule_id" feature="ruleId" dataType="string" optype="categorical"/></Output>
    <Item id="1" value="b2"/><Item id="2" value="butter"/>
    <Itemset id="A1" support="0.5"><ItemRef itemRef="1"/></Itemset>
    <Itemset id="C1" support="0.5"><ItemRef itemRef="2"/></Itemset>
    <AssociationRule id="R1" antecedent="A1" consequent="C1" support="0.4" confidence="0.8"/>
  </AssociationModel>
</PMML>)";
    const cpmml::Model model = load(document);
    const auto rule = [&](const std::string& bread) {
      cpmml::Input in;
      in["bread"] = bread;
      in["butter"] = std::string("0");
      const auto out = model.evaluate(in).str_outputs();
      const auto it = out.find("rule_id");
      return it == out.end() ? std::string("none") : it->second;
    };
    CHECK(rule("1") == "R1");
    CHECK(rule("0") == "none");
  }
}

// Design item P6.38, its verification (§6.4 load and eval gates): a tree
// ensemble whose trees list x and split on the TD field d = 2x, or on x with
// d unreferenced. The MiningModel instantiates d once for its trees, which
// read it in the MiningModel's view (bind::segment_needs), so no tree takes a
// private copy of the sample (InternalModel::segment_dag empty); a tree whose
// MiningField of x reads it in another view instantiates d itself; an
// unreferenced d is instantiated nowhere. The engine's DAG (core/dagbuilder.h,
// with the load's ReferenceMemo) agrees with the document-only rule the binder
// uses (bind::instantiated_derived_fields), whatever the reference's spelling
// in the text: between single quotes, or with a character reference (XML 1.0
// §4.1), the walk reading the parsed attribute values.
static void derived_referenced_forest() {
  const auto doc = [](const std::string& outer_x, const std::string& inner_x, const std::string& split,
                      const std::string& td = R"(<DerivedField name="d" optype="continuous" dataType="double"><Apply function="*"><FieldRef field="x"/><Constant dataType="double">2</Constant></Apply></DerivedField>)") {
    std::string trees;
    for (int t = 0; t < 3; ++t)
      trees += R"(<Segment id="t)" + std::to_string(t) +
               R"("><True/><TreeModel functionName="regression"><MiningSchema><MiningField name="x")" + inner_x +
               R"(/><MiningField name="y" usageType="target"/></MiningSchema><Node score="0"><True/><Node score="1"><SimplePredicate field=)" +
               split + R"( operator="lessThan" value="1"/></Node><Node score="2"><True/></Node></Node></TreeModel></Segment>)";
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <TransformationDictionary>)" +
           td + R"(</TransformationDictionary>
  <MiningModel functionName="regression"><MiningSchema><MiningField name="x")" +
           outer_x + R"(/><MiningField name="y" usageType="target"/></MiningSchema>
    <Segmentation multipleModelMethod="sum">)" +
           trees + "</Segmentation></MiningModel></PMML>";
  };
  using Names = std::vector<std::string>;
  struct Expected {
    Names mining;    // the MiningModel's DAG
    Names tree;      // each tree's DAG
    Names private_;  // each tree's segment_dag
  };
  const auto check = [&](const std::string& label, const std::string& document, const Expected& expected) {
    // The document-only rule.
    pugi::xml_document xml;
    CHECK(xml.load_string(document.c_str()));
    const pugi::xml_node mining = xml.child("PMML").child("MiningModel");
    if (cpmml::bind::instantiated_derived_fields(mining) != expected.mining)
      std::cerr << "  " << label << ": document rule, MiningModel\n";
    CHECK(cpmml::bind::instantiated_derived_fields(mining) == expected.mining);
    for (pugi::xml_node segment : mining.child("Segmentation").children("Segment"))
      CHECK(cpmml::bind::instantiated_derived_fields(segment.child("TreeModel")) == expected.tree);
    // The engine.
    const std::string path = write_document(document);
    const std::unique_ptr<InternalEvaluator> evaluator = ModelBuilder::build(path, false);
    std::remove(path.c_str());
    const auto* ensemble = dynamic_cast<const ModelEvaluator<EnsembleModel>*>(evaluator.get());
    CHECK(ensemble != nullptr);
    if (!ensemble) return;
    if (ensemble->model.derivedfields_dag != expected.mining) std::cerr << "  " << label << ": engine, MiningModel\n";
    CHECK(ensemble->model.derivedfields_dag == expected.mining);
    CHECK(ensemble->model.ensemble.size() == 3);
    for (const Segment& segment : ensemble->model.ensemble) {
      if (segment.model->derivedfields_dag != expected.tree || segment.model->segment_dag != expected.private_)
        std::cerr << "  " << label << ": engine, tree\n";
      CHECK(segment.model->derivedfields_dag == expected.tree);
      CHECK(segment.model->segment_dag == expected.private_);
    }
    // x = 0.25: d = 0.5 < 1 and x < 1, every tree scores 1; x = 2: every tree 2.
    const cpmml::Model model = load(document);
    cpmml::Input in;
    in["x"] = std::string("0.25");
    CHECK(model.evaluate(in).as_double() == 3);
    in["x"] = std::string("2");
    CHECK(model.evaluate(in).as_double() == 6);
  };
  const Names d{"d"}, none{};
  // Trees split on d, in the MiningModel's view: d is the MiningModel's.
  check("forest_td", doc("", "", R"("d")"), {d, d, none});
  check("forest_td optype", doc(R"( optype="continuous")", R"( optype="continuous")", R"("d")"), {d, d, none});
  // A tree MiningField of x with an optype of its own: each tree's d.
  check("forest_td own view", doc("", R"( optype="continuous")", R"("d")"), {none, d, d});
  // Design item P6.41 (B83): a tree MiningField of x with a treatment of its
  // own applies it to the MiningModel's x (a step first in segment_dag,
  // ensemblemodel/segment_scope.h bind_input_steps), so d over it is each
  // tree's instance, after the step (FieldScope.html: TransformationDictionary
  // DerivedFields "can only reference: MiningFields from the MiningSchema of
  // that model element"). One without a treatment of its own (an explicit
  // returnInvalid, outliers asIs, bounds alone, missingValueTreatment, which
  // is "for information only, unless the value is returnInvalid", a value
  // cPMML does not support, EnumSupport::UNSUPPORTED) passes x on: d stays the MiningModel's.
  const Names stepped{std::string(1, '\x1f') + "input step of x", "d"};
  check("forest_td replacement", doc("", R"( missingValueReplacement="0.25")", R"("d")"), {none, d, stepped});
  check("forest_td asMissing", doc("", R"( invalidValueTreatment="asMissing")", R"("d")"), {none, d, stepped});
  check("forest_td extreme", doc("", R"( outliers="asExtremeValues" lowValue="-5" highValue="5")", R"("d")"),
        {none, d, stepped});
  check("forest_td returnInvalid", doc("", R"( invalidValueTreatment="returnInvalid")", R"("d")"), {d, d, none});
  check("forest_td outliers asIs", doc("", R"( outliers="asIs" lowValue="0" highValue="1")", R"("d")"), {d, d, none});
  check("forest_td bounds", doc("", R"( lowValue="0" highValue="1")", R"("d")"), {d, d, none});
  check("forest_td mvt", doc("", R"( missingValueTreatment="asMean")", R"("d")"), {d, d, none});
  // invalidValueTreatment="asIs" alone over x, which declares no missing
  // marker: its steps keep every value, so no step
  // (MiningField::treats_enclosing_value); with a marker it is one
  // (fix_segment_active_asis_marker).
  check("forest_td asIs", doc("", R"( invalidValueTreatment="asIs")", R"("d")"), {d, d, none});
  {
    std::string marked = doc("", R"( invalidValueTreatment="asIs")", R"("d")");
    const std::string plain = R"(<DataField name="x" optype="continuous" dataType="double"/>)";
    marked.replace(marked.find(plain), plain.size(),
                   R"(<DataField name="x" optype="continuous" dataType="double"><Value value="-999" property="missing"/></DataField>)");
    check("forest_td asIs marker", marked, {none, d, stepped});
  }
  // A tree that splits on x itself and treats it: the step only.
  check("forest_x replacement", doc("", R"( missingValueReplacement="0.25")", R"("x")"),
        {none, none, Names{stepped[0]}});
  // d unreferenced: instantiated nowhere (every tree's body is walked).
  check("forest_x", doc("", "", R"("x")"), {none, none, none});
  // References spelled otherwise in the text: between single quotes, and
  // with a character reference.
  check("forest_td quotes", doc("", "", "'d'"), {d, d, none});
  check("forest_td charref", doc("", "", R"("&#100;")"), {d, d, none});
  check("forest_x charref", doc("", "", R"("x")",
                                R"(<DerivedField name="&#100;" optype="continuous" dataType="double"><Apply function="*"><FieldRef field="x"/><Constant dataType="double">2</Constant></Apply></DerivedField>)"),
        {none, none, none});
}

// Design item P6.41 (B83): a LocalTransformations DerivedField of the
// MiningModel is the MiningModel's field, computed from the MiningModel's
// value of its inputs (FieldScope.html: a sub-model's MiningSchema "can refer
// to any fields defined within the parent model's scope, including ...
// DerivedFields defined in the LocalTransformations of the parent model"),
// so a segment that treats x reads the MiningModel's d = 2x, not one over
// its own x (JPMML 1.7.7 refuses the document: "Field "d" is not defined"),
// whether the segment lists d or reads it unlisted (Q3); a
// TransformationDictionary d is the segment's own instance over its x
// (fix_segment_active_derived).
static void segment_active_parent_local() {
  const auto doc = [](const std::string& extra) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <MiningModel functionName="regression"><MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>
    <LocalTransformations><DerivedField name="d" optype="continuous" dataType="double"><Apply function="*"><FieldRef field="x"/><Constant dataType="double">2</Constant></Apply></DerivedField></LocalTransformations>
    <Segmentation multipleModelMethod="selectFirst"><Segment id="1"><True/>
      <RegressionModel functionName="regression"><MiningSchema><MiningField name="x" missingValueReplacement="5"/>)" +
           extra + R"(<MiningField name="y" usageType="target"/></MiningSchema>
        <RegressionTable intercept="1"><NumericPredictor name="d" coefficient="1"/></RegressionTable>
      </RegressionModel></Segment></Segmentation></MiningModel></PMML>)";
  };
  for (const std::string extra : {std::string(), std::string(R"(<MiningField name="d"/>)")}) {
    const cpmml::Model model = load(doc(extra));
    cpmml::Input in;
    in["x"] = std::string("50");
    CHECK(model.evaluate(in).as_double() == 101);
    in.erase("x");
    CHECK(model.evaluate(in).as_string().empty());
  }
}

// P6.53 (B132): PredictorTerm@name names the term, no field (Regression.html:
// "The name attribute allows this term to be referenced by elements of
// Statistics"): a TD or LocalTransformations DerivedField d over the string s
// that only a PredictorTerm's name names is not instantiated, so s = "abc"
// scores y = 1 + x * x. JPMML 1.7.7 alike: 2.0, 1.0625, 10.0 (probes
// p6s/p6_53_predictorterm_name/probe/td.pmml, local.pmml).
static void predictorterm_name_not_reference() {
  const std::string d =
      R"(<DerivedField name="d" optype="continuous" dataType="double"><FieldRef field="s"/></DerivedField>)";
  const auto document = [](const std::string& td, const std::string& local) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="s" optype="categorical" dataType="string"/>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>)" +
           td + R"(
  <RegressionModel functionName="regression">
    <MiningSchema><MiningField name="s"/><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>)" +
           local + R"(
    <RegressionTable intercept="1"><PredictorTerm name="d" coefficient="1"><FieldRef field="x"/><FieldRef field="x"/></PredictorTerm></RegressionTable>
  </RegressionModel>
</PMML>)";
  };
  for (const std::string& doc : {document("<TransformationDictionary>" + d + "</TransformationDictionary>", ""),
                                 document("", "<LocalTransformations>" + d + "</LocalTransformations>")}) {
    pugi::xml_document xml;
    CHECK(xml.load_string(doc.c_str()));
    CHECK(cpmml::bind::instantiated_derived_fields(xml.child("PMML").child("RegressionModel")).empty());
    const cpmml::Model model = load(doc);
    cpmml::Input in;
    in["s"] = std::string("abc");
    in["x"] = std::string("1");
    CHECK(model.evaluate(in).as_double() == 2.0);
    in["s"] = std::string("2");
    in["x"] = std::string("0.25");
    CHECK(model.evaluate(in).as_double() == 1.0625);
  }
  // The term's FieldRefs stay references: a TD d2 = 2 * x read by one is
  // instantiated, y = 1 + d2 * x. JPMML 1.7.7 alike: 3.0, 1.125 (probe
  // p6s/p6_53_predictorterm_name/probe/fieldref_d2.pmml).
  {
    std::string doc = document("<TransformationDictionary>" + d +
                                   R"(<DerivedField name="d2" optype="continuous" dataType="double"><Apply function="*"><FieldRef field="x"/><Constant dataType="double">2</Constant></Apply></DerivedField>)"
                                   "</TransformationDictionary>",
                               "");
    const std::string term = R"(<FieldRef field="x"/><FieldRef field="x"/>)";
    doc.replace(doc.find(term), term.size(), R"(<FieldRef field="d2"/><FieldRef field="x"/>)");
    pugi::xml_document xml;
    CHECK(xml.load_string(doc.c_str()));
    CHECK(cpmml::bind::instantiated_derived_fields(xml.child("PMML").child("RegressionModel")) ==
          std::vector<std::string>{"d2"});
    const cpmml::Model model = load(doc);
    cpmml::Input in;
    in["s"] = std::string("abc");
    in["x"] = std::string("1");
    CHECK(model.evaluate(in).as_double() == 3.0);
    in["s"] = std::string("2");
    in["x"] = std::string("0.25");
    CHECK(model.evaluate(in).as_double() == 1.125);
  }
}

// Design item P6.38 (redo): what a model element references is read by a walk
// over the parsed elements (bind::referenced_names), never from the
// document's text. The names below are the cases a text search gets wrong: a
// name with markup characters ("a>b", "a&b", written "a&gt;b", "a&amp;b"), a
// name that is a prefix of another (d and d2), and names that stand in the
// document only where they are no reference (an Extension's FieldRef and
// attributes, the model's modelName and algorithmName, the Header, a
// comment, a Constant's text). The engine's DAG and the document-only rule
// (the binder's) must both be {a>b, d2}, the referenced ones.
static void derived_referenced_names() {
  const std::string fail_s = R"(optype="continuous" dataType="double"><FieldRef field="s"/></DerivedField>)";
  const std::string td = R"(<TransformationDictionary>
    <DerivedField name="a&amp;b" )" + fail_s + R"(
    <DerivedField name="d" )" + fail_s + R"(
    <DerivedField name="a" )" + fail_s + R"(
    <DerivedField name="a&gt;b" optype="continuous" dataType="double"><Apply function="+"><FieldRef field="x"/><Constant dataType="double">1</Constant></Apply></DerivedField>
    <DerivedField name="d2" optype="continuous" dataType="double"><Apply function="*"><FieldRef field="x"/><Constant dataType="double">2</Constant></Apply></DerivedField>
  </TransformationDictionary>)";
  const std::string head = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header description="a&amp;b d"/>
  <!-- a&b "a&amp;b" d "d" -->
  <DataDictionary>
    <DataField name="s" optype="categorical" dataType="string"/>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>)" + td;
  const std::string ms =
      R"(<MiningSchema><MiningField name="s"/><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>)";
  const std::string document = head + R"(
  <RegressionModel functionName="regression" modelName="d" algorithmName="a&amp;b">
    <Extension name="a&amp;b" value="d"><FieldRef field="a&amp;b"/><NumericPredictor name="d" coefficient="1"/></Extension>)" +
                               ms + R"(
    <Output>
      <OutputField name="o" optype="continuous" dataType="double" feature="transformedValue"><FieldRef field="a&gt;b"/></OutputField>
      <OutputField name="c" optype="categorical" dataType="string" feature="transformedValue"><Constant dataType="string">a&amp;b</Constant></OutputField>
    </Output>
    <RegressionTable intercept="1"><NumericPredictor name="d2" coefficient="1"/></RegressionTable>
  </RegressionModel>
</PMML>)";
  const std::vector<std::string> expected{"a>b", "d2"};  // sorted: the two orders may differ
  const auto sorted = [](std::vector<std::string> names) {
    std::sort(names.begin(), names.end());
    return names;
  };
  {
    pugi::xml_document xml;
    CHECK(xml.load_string(document.c_str()));
    CHECK(sorted(cpmml::bind::instantiated_derived_fields(xml.child("PMML").child("RegressionModel"))) == expected);
    const std::string path = write_document(document);
    const std::unique_ptr<InternalEvaluator> evaluator = ModelBuilder::build(path, false);
    std::remove(path.c_str());
    const auto* regression = dynamic_cast<const ModelEvaluator<RegressionModel>*>(evaluator.get());
    CHECK(regression != nullptr);
    if (regression) CHECK(sorted(regression->model.derivedfields_dag) == expected);
    // s = "abc" is no double: a, a&b and d would fail the record (D42).
    // JPMML 1.7.7 alike: y = 3, o = 2 (probe
    // p6l/p6_38_td_referenced_only/probe/names.pmml).
    const cpmml::Model model = load(document);
    cpmml::Input in;
    in["s"] = std::string("abc");
    in["x"] = std::string("1");
    CHECK(model.evaluate(in).as_double() == 3.0);
  }
  // The same in segments (the MiningModel reads its segments' bodies,
  // segment_needs; each tree takes the load's memo): d2 is read by a tree's
  // predicate, a>b by the second Segment's predicate; a&b and d only in the
  // first tree's Extension and in modelName attributes.
  const std::string tree_ms =
      R"(<MiningSchema><MiningField name="x"/><MiningField name="s"/><MiningField name="y" usageType="target"/></MiningSchema>)";
  const std::string forest = head + R"(
  <MiningModel functionName="regression" modelName="d">)" + ms + R"(
    <Segmentation multipleModelMethod="sum">
      <Segment id="t1"><True/>
        <TreeModel functionName="regression" modelName="a&amp;b">
          <Extension name="d"><SimplePredicate field="a&amp;b" operator="lessThan" value="1"/><FieldRef field="d"/></Extension>)" +
                             tree_ms + R"(
          <Node score="0"><True/><Node score="1"><SimplePredicate field="d2" operator="lessThan" value="1"/></Node><Node score="2"><True/></Node></Node>
        </TreeModel>
      </Segment>
      <Segment id="t2"><SimplePredicate field="a&gt;b" operator="greaterThan" value="0"/>
        <TreeModel functionName="regression">)" +
                             tree_ms + R"(
          <Node score="10"><True/><Node score="20"><SimplePredicate field="x" operator="lessThan" value="1"/></Node></Node>
        </TreeModel>
      </Segment>
    </Segmentation>
  </MiningModel>
</PMML>)";
  {
    pugi::xml_document xml;
    CHECK(xml.load_string(forest.c_str()));
    const pugi::xml_node mining = xml.child("PMML").child("MiningModel");
    CHECK(sorted(cpmml::bind::instantiated_derived_fields(mining)) == expected);
    const pugi::xml_node t1 = mining.child("Segmentation").child("Segment");
    CHECK(cpmml::bind::instantiated_derived_fields(t1.child("TreeModel")) == std::vector<std::string>{"d2"});
    CHECK(cpmml::bind::instantiated_derived_fields(t1.next_sibling("Segment").child("TreeModel")).empty());
    const std::string path = write_document(forest);
    const std::unique_ptr<InternalEvaluator> evaluator = ModelBuilder::build(path, false);
    std::remove(path.c_str());
    const auto* ensemble = dynamic_cast<const ModelEvaluator<EnsembleModel>*>(evaluator.get());
    CHECK(ensemble != nullptr);
    if (ensemble) {
      CHECK(sorted(ensemble->model.derivedfields_dag) == expected);
      // The first tree could instantiate d2 itself (its MiningSchema lists
      // x) and reads the MiningModel's instance (segment_dag empty), as in
      // derived_referenced_forest.
      CHECK(ensemble->model.ensemble.size() == 2);
      if (ensemble->model.ensemble.size() == 2) {
        CHECK(ensemble->model.ensemble[0].model->derivedfields_dag == std::vector<std::string>{"d2"});
        CHECK(ensemble->model.ensemble[1].model->derivedfields_dag.empty());
        for (const Segment& segment : ensemble->model.ensemble) CHECK(segment.model->segment_dag.empty());
      }
    }
    // JPMML 1.7.7: y = 21 for s = "2", x = 0.25 and for s = "z", x = -0.5
    // (probe names_seg.pmml).
    const cpmml::Model model = load(forest);
    cpmml::Input in;
    in["s"] = std::string("z");
    in["x"] = std::string("-0.5");
    CHECK(model.evaluate(in).as_double() == 21.0);
  }

  // A segment's MiningField is a reference to the field of its MiningModel
  // it names, whatever its attributes (FieldScope.html: "For sub-models,
  // their MiningSchema can refer to any fields defined within the parent
  // model's scope, including ... DerivedFields defined in the
  // LocalTransformations of the parent model"; "Within a model element, all
  // data must flow in through its MiningSchema"): the MiningModel
  // instantiates its local e (a double over s) for the segment, which reads
  // nothing else of it, so s = "abc" is an invalid record, as on base
  // c1da47d. JPMML 1.7.7 evaluates a field only when a value is read and
  // scores y = 2 (probes segms0.pmml, segms104.pmml): D86. The segment
  // MiningField's treatments are not applied (B83, open); segment_needs
  // compares only its optype.
  for (const std::string& attributes :
       {std::string(), std::string(R"( optype="continuous" invalidValueTreatment="asMissing" missingValueReplacement="5" usageType="supplementary")")}) {
    const std::string segms = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="s" optype="categorical" dataType="string"/>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <MiningModel functionName="regression">)" + ms + R"(
    <LocalTransformations><DerivedField name="e" )" + fail_s + R"(</LocalTransformations>
    <Segmentation multipleModelMethod="selectFirst"><Segment id="1"><True/>
      <RegressionModel functionName="regression">
        <MiningSchema><MiningField name="x"/><MiningField name="e")" + attributes + R"(/><MiningField name="y" usageType="target"/></MiningSchema>
        <RegressionTable intercept="1"><NumericPredictor name="x" coefficient="1"/></RegressionTable>
      </RegressionModel></Segment></Segmentation>
  </MiningModel>
</PMML>)";
    pugi::xml_document xml;
    CHECK(xml.load_string(segms.c_str()));
    CHECK(cpmml::bind::instantiated_derived_fields(xml.child("PMML").child("MiningModel")) ==
          std::vector<std::string>{"e"});
    const cpmml::Model model = load(segms);
    cpmml::Input in;
    in["s"] = std::string("abc");
    in["x"] = std::string("1");
    bool invalid = false;
    try {
      model.evaluate(in);
    } catch (const cpmml::InvalidValueException&) {
      invalid = true;
    }
    CHECK(invalid);
    in["s"] = std::string("2");
    CHECK(model.evaluate(in).as_double() == 2.0);
  }
}

// ---- P6.12: an ordinal field of any type is ordered by its Values ---------
//
// DataDictionary.html: "For ordinal fields, if a sequence of Value elements
// is given, the sequence defines the ascending order on the respective
// field"; "If no Value elements are given, the order is always assumed to be
// the ascending order of the representation type. For example, if the
// representation type is integer, an order must only be given explicitly
// via a respective sequence of Value elements in case an order different
// from the natural order of integers should be used." The integer Values
// 3, 1, 2 order 3 < 1 < 2. A number is placed by its value in the field's
// type (the double Constant 2.0 is the Value 2); a document number that is
// none of the Values is D47's load error, as a string is (P6.9). ±INF
// against the same infinity stays indeterminate (D9), Values or not. Base
// 00e945c ordered every non-string ordinal by its natural order and loaded
// each refused document.
static void ordinal_numeric_order() {
  const auto doc = [](const std::string& expression, const std::string& mining_c = "") {
    return std::string(R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="o" optype="ordinal" dataType="integer"><Value value="3"/><Value value="1"/><Value value="2"/><Value value="9" property="invalid"/></DataField>
    <DataField name="d" optype="ordinal" dataType="double"><Value value="INF"/><Value value="0"/><Value value="-INF"/></DataField>
    <DataField name="f" optype="ordinal" dataType="float"><Value value="0.1"/><Value value="-1"/></DataField>
    <DataField name="c" optype="continuous" dataType="integer"><Value value="3"/><Value value="1"/><Value value="2"/></DataField>
    <DataField name="n" optype="ordinal" dataType="integer"/>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <RegressionModel functionName="regression">
    <MiningSchema><MiningField name="o"/><MiningField name="d"/><MiningField name="f"/><MiningField name="c")") +
           mining_c + R"(/><MiningField name="n"/><MiningField name="y" usageType="target"/></MiningSchema>
    <Output>
      <OutputField name="t" dataType="string" feature="transformedValue">)" +
           expression + R"(</OutputField>
    </Output>
    <RegressionTable intercept="1"/>
  </RegressionModel>
</PMML>)";
  };
  const std::string code = "E-ORDINAL-VALUE-UNKNOWN: ";
  const std::string basis =
      "(Values \"3\", \"1\", \"2\"; DataDictionary.html: \"For ordinal fields, if a sequence of Value elements "
      "is given, the sequence defines the ascending order\": a value outside it has no place in the order, D47)";
  // D47 for a number: every ordering, a typed Constant on the right, the full
  // message; untyped on the left; a double that is no integer; an invalid
  // Value; a float Constant against float Values (0.1f is a Value, 0.1 as a
  // double is not: compared in double, §2.5, D1).
  for (const std::string fn : {"lessThan", "lessOrEqual", "greaterThan", "greaterOrEqual"})
    CHECK(load_error(doc("<Apply function=\"" + fn +
                         "\"><FieldRef field=\"o\"/><Constant dataType=\"integer\">5</Constant></Apply>")) ==
          code + "Apply \"" + fn + "\" in RegressionModel: \"5\" is not a Value of ordinal field \"o\" " + basis);
  CHECK(contains(load_error(doc(R"(<Apply function="lessThan"><Constant>7</Constant><FieldRef field="o"/></Apply>)")),
                 code + "Apply \"lessThan\" in RegressionModel: \"7\" is not a Value of ordinal field \"o\""));
  CHECK(contains(load_error(doc(
                     R"(<Apply function="lessThan"><FieldRef field="o"/><Constant dataType="double">2.5</Constant></Apply>)")),
                 "\"2.5\" is not a Value of ordinal field \"o\""));
  CHECK(contains(load_error(doc(R"(<Apply function="lessThan"><FieldRef field="o"/><Constant>9</Constant></Apply>)")),
                 "\"9\" is not a Value"));
  CHECK(contains(load_error(doc(
                     R"(<Apply function="lessThan"><FieldRef field="f"/><Constant dataType="double">0.1</Constant></Apply>)")),
                 "\"0.1\" is not a Value of ordinal field \"f\""));
  // A continuous field with Values made ordinal by its MiningField.
  CHECK(contains(load_error(doc(R"(<Apply function="lessThan"><FieldRef field="c"/><Constant>5</Constant></Apply>)",
                                " optype=\"ordinal\"")),
                 "\"5\" is not a Value of ordinal field \"c\""));
  // Controls that load: a Value by its value (2.0, 1.0 as double, 0.1 float,
  // INF); equality; a missing Constant; no Values; a continuous field.
  for (const std::string e :
       {R"(<Apply function="lessThan"><FieldRef field="o"/><Constant dataType="double">2.0</Constant></Apply>)",
        R"(<Apply function="lessThan"><Constant>1</Constant><FieldRef field="o"/></Apply>)",
        R"(<Apply function="lessThan"><FieldRef field="f"/><Constant dataType="float">0.1</Constant></Apply>)",
        R"(<Apply function="lessThan"><FieldRef field="d"/><Constant dataType="double">INF</Constant></Apply>)",
        R"(<Apply function="equal"><FieldRef field="o"/><Constant>5</Constant></Apply>)",
        R"(<Apply function="lessThan"><FieldRef field="o"/><Constant dataType="integer" missing="true">5</Constant></Apply>)",
        R"(<Apply function="lessThan"><FieldRef field="n"/><Constant>5</Constant></Apply>)",
        R"(<Apply function="lessThan"><FieldRef field="c"/><Constant>5</Constant></Apply>)"})
    CHECK(load_error(doc(e)).empty());

  // The order per record.
  const auto score = [&](const std::string& expression, const std::string& mining_c = "") {
    const auto model = std::make_shared<const cpmml::Model>(load(doc(expression, mining_c)));
    return [model](const std::string& field, const std::string& v) {
      cpmml::Input in;
      in["o"] = std::string("3");
      in["d"] = std::string("0");
      in["f"] = std::string("0.1");
      in["c"] = std::string("3");
      in["n"] = std::string("1");
      in[field] = v;
      const auto out = model->evaluate(in).str_outputs();
      const auto it = out.find("t");
      return it == out.end() ? std::string("none") : it->second;
    };
  };
  {
    const auto t = score(R"(<Apply function="lessThan"><FieldRef field="o"/><Constant>2</Constant></Apply>)");
    CHECK(t("o", "3") == "true" && t("o", "1") == "true" && t("o", "2") == "false");
  }
  {
    // On the left: 1 < o holds for o = 2 only (3 < 1 < 2).
    const auto t = score(R"(<Apply function="lessThan"><Constant>1</Constant><FieldRef field="o"/></Apply>)");
    CHECK(t("o", "3") == "false" && t("o", "1") == "false" && t("o", "2") == "true");
  }
  {
    // INF < 0 < -INF; INF against INF is indeterminate (D9).
    const auto lt = score(R"(<Apply function="lessThan"><FieldRef field="d"/><Constant dataType="double">0</Constant></Apply>)");
    CHECK(lt("d", "INF") == "true" && lt("d", "0") == "false" && lt("d", "-INF") == "false");
    const auto le = score(
        R"(<Apply function="lessOrEqual"><FieldRef field="d"/><Constant dataType="double">INF</Constant></Apply>)");
    CHECK(le("d", "INF") == "none" && le("d", "0") == "false" && le("d", "-INF") == "false");
  }
  {
    const auto t = score(R"(<Apply function="lessThan"><FieldRef field="c"/><Constant>2</Constant></Apply>)",
                         " optype=\"ordinal\"");
    CHECK(t("c", "3") == "true" && t("c", "2") == "false");
    // Continuous: the natural order (the Values only restrict the valid ones).
    const auto u = score(R"(<Apply function="lessThan"><FieldRef field="c"/><Constant>2</Constant></Apply>)");
    CHECK(u("c", "3") == "false" && u("c", "1") == "true");
    // No Values: the natural order.
    const auto v = score(R"(<Apply function="lessThan"><FieldRef field="n"/><Constant>2</Constant></Apply>)");
    CHECK(v("n", "3") == "false" && v("n", "1") == "true");
  }

  // A SimplePredicate, in a tree (BoundPredicates) and in a segment's
  // predicate (the Predicate tree).
  const auto tree = [](const std::string& predicate) {
    return std::string(R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="o" optype="ordinal" dataType="integer"><Value value="3"/><Value value="1"/><Value value="2"/></DataField>
    <DataField name="y" optype="categorical" dataType="string"/>
  </DataDictionary>
  <TreeModel functionName="classification">
    <MiningSchema><MiningField name="o"/><MiningField name="y" usageType="target"/></MiningSchema>
    <Node score="r"><True/><Node score="T">)") +
           predicate + R"(</Node><Node score="F"><True/></Node></Node>
  </TreeModel>
</PMML>)";
  };
  for (const std::string op : {"lessThan", "lessOrEqual", "greaterThan", "greaterOrEqual"})
    CHECK(load_error(tree("<SimplePredicate field=\"o\" operator=\"" + op + "\" value=\"2.5\"/>")) ==
          code + "SimplePredicate field=\"o\" operator=\"" + op +
              "\" in TreeModel: value \"2.5\" is not a Value of ordinal field \"o\" " + basis);
  CHECK(load_error(tree(R"(<SimplePredicate field="o" operator="lessThan" value="2.0"/>)")).empty());
  CHECK(load_error(tree(R"(<SimplePredicate field="o" operator="equal" value="5"/>)")).empty());
  {
    const cpmml::Model model = load(tree(R"(<SimplePredicate field="o" operator="greaterThan" value="1"/>)"));
    const auto t = [&](const std::string& o) {
      cpmml::Input in;
      in["o"] = o;
      return model.evaluate(in).as_string();
    };
    CHECK(t("3") == "F" && t("1") == "F" && t("2") == "T");
  }
  const std::string segment = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="o" optype="ordinal" dataType="integer"><Value value="3"/><Value value="1"/><Value value="2"/></DataField>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <MiningModel functionName="regression">
    <MiningSchema><MiningField name="o"/><MiningField name="y" usageType="target"/></MiningSchema>
    <Segmentation multipleModelMethod="selectFirst">
      <Segment id="1"><SimplePredicate field="o" operator="lessOrEqual" value="VALUE"/>
        <RegressionModel functionName="regression"><MiningSchema><MiningField name="o"/><MiningField name="y" usageType="target"/></MiningSchema><RegressionTable intercept="1"/></RegressionModel>
      </Segment>
      <Segment id="2"><True/>
        <RegressionModel functionName="regression"><MiningSchema><MiningField name="o"/><MiningField name="y" usageType="target"/></MiningSchema><RegressionTable intercept="2"/></RegressionModel>
      </Segment>
    </Segmentation>
  </MiningModel>
</PMML>)";
  const auto with = [&](const std::string& value) {
    std::string d = segment;
    d.replace(d.find("VALUE"), 5, value);
    return d;
  };
  CHECK(contains(load_error(with("4")),
                 code + "SimplePredicate field=\"o\" operator=\"lessOrEqual\" in MiningModel: value \"4\" is not a "
                        "Value of ordinal field \"o\""));
  {
    const cpmml::Model model = load(with("3"));
    const auto t = [&](const std::string& o) {
      cpmml::Input in;
      in["o"] = o;
      return model.evaluate(in).as_string();
    };
    // o <= 3 holds for o = 3 only (3 is the least Value).
    CHECK(t("3") == "1.0" && t("1") == "2.0" && t("2") == "2.0");
  }

  // A NaN Value is a member (user decision 7a: "a NaN in a Value list matches
  // any NaN"; XML Schema Part 2 Second Edition, 3.2.5: "Not-a-number equals
  // itself"), so a NaN Constant or SimplePredicate value is no D47 load error
  // (base 00e945c and JPMML 1.7.7 load these documents). NaN takes the NaN
  // Value's place against another member (NaN < 2 < 1); NaN against NaN
  // stays indeterminate (comparisons keep NaN != NaN, D51).
  const auto nan_doc = [](const std::string& expression) {
    return std::string(R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="e" optype="ordinal" dataType="double"><Value value="NaN"/><Value value="2"/><Value value="1"/></DataField>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <RegressionModel functionName="regression">
    <MiningSchema><MiningField name="e"/><MiningField name="y" usageType="target"/></MiningSchema>
    <Output>
      <OutputField name="t" dataType="string" feature="transformedValue">)") +
           expression + R"(</OutputField>
    </Output>
    <RegressionTable intercept="1"/>
  </RegressionModel>
</PMML>)";
  };
  {
    const std::string lt_nan =
        R"(<Apply function="lessThan"><FieldRef field="e"/><Constant dataType="double">NaN</Constant></Apply>)";
    CHECK(load_error(nan_doc(lt_nan)).empty());
    CHECK(load_error(nan_doc(R"(<Apply function="greaterThan"><Constant dataType="double">NaN</Constant><FieldRef field="e"/></Apply>)"))
              .empty());
    const auto model = std::make_shared<const cpmml::Model>(load(nan_doc(lt_nan)));
    const auto t = [&](const std::string& e) {
      cpmml::Input in;
      in["e"] = e;
      const auto out = model->evaluate(in).str_outputs();
      const auto it = out.find("t");
      return it == out.end() ? std::string("none") : it->second;
    };
    CHECK(t("2") == "false" && t("1") == "false");
    const auto gt = std::make_shared<const cpmml::Model>(load(nan_doc(
        R"(<Apply function="greaterThan"><FieldRef field="e"/><Constant dataType="double">NaN</Constant></Apply>)")));
    cpmml::Input in;
    in["e"] = std::string("1");
    CHECK(gt->evaluate(in).str_outputs().at("t") == "true");
    // A value outside the Values is still D47's load error.
    CHECK(contains(load_error(nan_doc(
                       R"(<Apply function="lessThan"><FieldRef field="e"/><Constant dataType="double">3</Constant></Apply>)")),
                   "\"3\" is not a Value of ordinal field \"e\""));
    // The order itself: NaN < 2 < 1, NaN against NaN unordered.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const cpmml::compare::OrdinalOrder order(
        std::vector<cpmml::types::Value>{cpmml::types::Double{nan}, cpmml::types::Double{2}, cpmml::types::Double{1}});
    CHECK(order.rank(cpmml::types::Double{nan}) == 0 && order.rank(cpmml::types::Float{std::nanf("")}) == 0);
    CHECK(order.order(cpmml::types::Double{nan}, cpmml::types::Double{1}) == std::partial_ordering::less);
    CHECK(order.order(cpmml::types::Double{nan}, cpmml::types::Double{nan}) == std::partial_ordering::unordered);
    CHECK(cpmml::types::same_member(cpmml::types::Double{nan}, cpmml::types::Double{nan}));
    CHECK(!cpmml::types::same_member(cpmml::types::Double{nan}, cpmml::types::Double{1}));
  }
  {
    const std::string nan_tree = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="e" optype="ordinal" dataType="double"><Value value="NaN"/><Value value="2"/><Value value="1"/></DataField>
    <DataField name="y" optype="categorical" dataType="string"/>
  </DataDictionary>
  <TreeModel functionName="classification">
    <MiningSchema><MiningField name="e"/><MiningField name="y" usageType="target"/></MiningSchema>
    <Node score="r"><True/><Node score="T"><SimplePredicate field="e" operator="greaterThan" value="NaN"/></Node><Node score="F"><True/></Node></Node>
  </TreeModel>
</PMML>)";
    CHECK(load_error(nan_tree).empty());
    const cpmml::Model model = load(nan_tree);
    cpmml::Input in;
    in["e"] = std::string("2");
    CHECK(model.evaluate(in).as_string() == "T");
  }

  // A Value that is no value of the field's type (`abc` on an integer
  // DerivedField) is no value of the field: it takes no place in the order,
  // the remaining Values keep their sequence (3 < 2), and the document loads
  // as it did on base 00e945c (the binder warns, W-VALUE-NOT-OF-TYPE). D47
  // reads the remaining Values. With no Value left, the natural order.
  const auto derived = [](const std::string& values, const std::string& function, const std::string& c) {
    return std::string(R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="integer"/>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <TransformationDictionary>
    <DerivedField name="k" optype="ordinal" dataType="integer"><FieldRef field="x"/>)") +
           values + R"(</DerivedField>
  </TransformationDictionary>
  <RegressionModel functionName="regression">
    <MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>
    <Output>
      <OutputField name="t" dataType="string" feature="transformedValue"><Apply function=")" +
           function + R"("><FieldRef field="k"/><Constant dataType="integer">)" + c + R"(</Constant></Apply></OutputField>
    </Output>
    <RegressionTable intercept="1"/>
  </RegressionModel>
</PMML>)";
  };
  const std::string bad = R"(<Value value="3"/><Value value="abc"/><Value value="2"/>)";
  CHECK(load_error(derived(bad, "lessThan", "2")).empty());
  CHECK(load_error(derived(bad, "equal", "3")).empty());
  CHECK(load_error(derived(bad, "lessThan", "1")) ==
        code + "Apply \"lessThan\" in RegressionModel: \"1\" is not a Value of ordinal field \"k\" (Values \"3\", "
               "\"2\"; DataDictionary.html: \"For ordinal fields, if a sequence of Value elements is given, the "
               "sequence defines the ascending order\": a value outside it has no place in the order, D47)");
  const auto per_record = [&](const std::string& values, const std::string& function, const std::string& c) {
    const auto model = std::make_shared<const cpmml::Model>(load(derived(values, function, c)));
    return [model](const std::string& x) {
      cpmml::Input in;
      in["x"] = x;
      const auto out = model->evaluate(in).str_outputs();
      const auto it = out.find("t");
      return it == out.end() ? std::string("none") : it->second;
    };
  };
  {
    // 3 < 2: lessThan(k, 2) for k = 3 holds; 7 and 1 have no place.
    const auto t = per_record(bad, "lessThan", "2");
    CHECK(t("3") == "true" && t("2") == "false" && t("7") == "none" && t("1") == "none");
    const auto e = per_record(bad, "equal", "3");
    CHECK(e("3") == "true" && e("2") == "false");
    // No Value of the type at all: the natural order.
    const auto n = per_record(R"(<Value value="abc"/><Value value="def"/>)", "lessThan", "2");
    CHECK(n("3") == "false" && n("1") == "true");
  }
}

// ---- P6.6: trailing blanks of categorical string inputs --------------------
//
// DataDictionary.html: "Trailing blanks in categorical input values are not
// significant, and categorical values in PMML must not have trailing blanks.
// Leading blanks are significant." BuiltinFunctions.html trimBlanks: "Blanks
// include tab and newline characters." The XML blanks (space, tab, LF, CR)
// at the end of the input of a categorical string field are dropped; the
// fixtures cannot carry LF or CR (the CSV reader splits lines and drops CR),
// so they are checked here, with the residual's blanks-only actual value.
static void trailing_blanks() {
  const std::string document = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="c" optype="categorical" dataType="string"><Value value="a"/><Value value="b"/></DataField>
    <DataField name="o" optype="ordinal" dataType="string"><Value value="a"/><Value value="b"/></DataField>
    <DataField name="m" optype="categorical" dataType="string"><Value value="NA" property="missing"/></DataField>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <RegressionModel functionName="regression">
    <MiningSchema>
      <MiningField name="c"/><MiningField name="o"/><MiningField name="m" missingValueReplacement="R"/>
      <MiningField name="y" usageType="target"/>
    </MiningSchema>
    <Output>
      <OutputField name="o_m" optype="categorical" dataType="string" feature="transformedValue"><FieldRef field="m"/></OutputField>
      <OutputField name="o_c" optype="categorical" dataType="string" feature="transformedValue"><FieldRef field="c"/></OutputField>
    </Output>
    <RegressionTable intercept="0">
      <CategoricalPredictor name="c" value="a" coefficient="1"/><CategoricalPredictor name="c" value="b" coefficient="2"/>
      <CategoricalPredictor name="o" value="a" coefficient="10"/><CategoricalPredictor name="o" value="b" coefficient="20"/>
    </RegressionTable>
  </RegressionModel>
</PMML>)";
  const cpmml::Model model = load(document);
  const auto input = [](const std::string& c, const std::string& o, const std::string& m) {
    cpmml::Input in;
    in["c"] = c;
    in["o"] = o;
    in["m"] = m;
    return in;
  };
  for (const std::string& c : {"a", "a ", "a\n", "a\r", "a\r\n", "a \t\r\n"}) {
    const cpmml::Result r = model.evaluate(input(c, "b", "x"));
    CHECK(r.as_double() == 21);
    CHECK(r.str_outputs()["o_c"] == "a");
  }
  // Leading blanks are significant: " a" is no Value of c (returnInvalid).
  CHECK(throws<cpmml::InvalidValueException>([&] { model.evaluate(input(" a", "b", "x")); }));
  // An ordinal field keeps its text: "b " is no Value of o.
  CHECK(throws<cpmml::InvalidValueException>([&] { model.evaluate(input("a", "b ", "x")); }));
  CHECK(throws<cpmml::InvalidValueException>([&] { model.evaluate(input("a", "b\n", "x")); }));
  // The marker NA, with trailing blanks; blanks only is the empty string, as
  // "" is (P6.8, B37), no marker; an absent m is missing.
  for (const std::string& m : {"NA", "NA ", "NA\n", "NA\r\n"})
    CHECK(model.evaluate(input("a", "b", m)).str_outputs()["o_m"] == "R");
  for (const std::string& m : {"", " \n", "\r"}) {
    const auto out = model.evaluate(input("a", "b", m)).str_outputs();
    CHECK(out.count("o_m") && out.at("o_m").empty());
  }
  {
    cpmml::Input absent = input("a", "b", "x");
    absent.erase("m");
    CHECK(model.evaluate(absent).str_outputs()["o_m"] == "R");
  }
  CHECK(model.evaluate(input("a", "b", "x\n")).str_outputs()["o_m"] == "x");
  CHECK(model.evaluate(input("a", "b", " x")).str_outputs()["o_m"] == " x");
  // A form feed or NBSP is no XML blank: kept, and no Value of c.
  CHECK(throws<cpmml::InvalidValueException>([&] { model.evaluate(input("a\f", "b", "x")); }));
  CHECK(throws<cpmml::InvalidValueException>([&] { model.evaluate(input("a\xc2\xa0", "b", "x")); }));

  // The residual's actual value of a categorical string target: blanks only
  // is the empty string "" is (P6.8, B37). Neither is a Value of t, so under
  // the default invalidValueTreatment returnInvalid both fail the record, as
  // an input's would (P6.18, B70); asIs keeps them, the same value.
  const cpmml::Model clf = load(R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="t" optype="categorical" dataType="string"><Value value="a"/><Value value="b"/></DataField>
  </DataDictionary>
  <TreeModel functionName="classification">
    <MiningSchema><MiningField name="x"/><MiningField name="t" usageType="target" invalidValueTreatment="asIs"/></MiningSchema>
    <Output><OutputField name="r" optype="continuous" dataType="double" feature="residual" targetField="t"/></Output>
    <Node score="a"><True/>
      <ScoreDistribution value="a" recordCount="40"/><ScoreDistribution value="b" recordCount="10"/>
    </Node>
  </TreeModel>
</PMML>)");
  const auto residual = [&](const std::string& t) {
    cpmml::Input in;
    in["x"] = std::string("1");
    in["t"] = t;
    const auto out = clf.evaluate(in).num_outputs();
    const auto it = out.find("r");
    return it == out.end() ? std::string("none") : std::to_string(it->second);
  };
  CHECK(residual("a\r\n") == residual("a"));
  CHECK(residual("b\n") == residual("b"));
  CHECK(residual("a") != residual("b"));
  CHECK(residual(" \t\n") == residual(""));
}

// P6.8 (B37): "" is the empty string or a malformed value for the caller's
// inputs only. A document's own empty InlineTable cell keeps its missing
// meaning, so a NearestNeighborModel whose KNNInputs are DerivedFields (its
// TrainingInstances read through the MiningSchema and LocalTransformations,
// knnmodel.h) and whose double cell <x></x> is empty loads as before P6.8
// (JPMML 1.7.7 refuses it: ValueCheckException, Field "x" cannot accept
// invalid value "", D54).
static void document_empty_cells() {
  const auto knn = [](const std::string& cell) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="n" optype="continuous" dataType="integer"/>
    <DataField name="z" optype="continuous" dataType="double"/>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <NearestNeighborModel functionName="regression" numberOfNeighbors="2" continuousScoringMethod="average">
    <MiningSchema>
      <MiningField name="x"/><MiningField name="n"/><MiningField name="z"/>
      <MiningField name="y" usageType="target"/>
    </MiningSchema>
    <LocalTransformations>
      <DerivedField name="dx" optype="continuous" dataType="double">
        <Apply function="*"><FieldRef field="x"/><Constant>2</Constant></Apply>
      </DerivedField>
    </LocalTransformations>
    <TrainingInstances>
      <InstanceFields>
        <InstanceField field="x" column="x"/><InstanceField field="n" column="n"/>
        <InstanceField field="z" column="z"/><InstanceField field="y" column="y"/>
      </InstanceFields>
      <InlineTable>
        <row><x>0</x><n>1</n><z>0</z><y>1</y></row>
        <row><x>1</x><n>1</n><z>0</z><y>2</y></row>
        <row><x>0</x><n>1</n><z>1</z><y>4</y></row>
        )" + cell + R"(
      </InlineTable>
    </TrainingInstances>
    <ComparisonMeasure kind="distance"><minkowski p-parameter="3"/></ComparisonMeasure>
    <KNNInputs><KNNInput field="dx"/><KNNInput field="z"/></KNNInputs>
  </NearestNeighborModel>
</PMML>)";
  };
  const auto loads_any = [](const std::string& document) {
    const std::string path = write_document(document);
    bool ok = true;
    try {
      cpmml::Model model(path, false);
    } catch (const std::exception&) {
      ok = false;
    }
    std::remove(path.c_str());
    return ok;
  };
  CHECK(loads_any(knn("<row><x>1</x><n>1</n><z>1</z><y>8</y></row>")));
  CHECK(loads_any(knn("<row><x></x><n>1</n><z>1</z><y>16</y></row>")));    // an empty double cell
  CHECK(loads_any(knn("<row><x>1</x><n></n><z>1</z><y>16</y></row>")));    // an empty integer cell
  CHECK(loads_any(knn("<row><x>1</x><n>1</n><z>  </z><y>16</y></row>")));  // blanks only: no text
}

// P6.24 (B79, D65): a NearestNeighborModel training cell read through the
// MiningSchema (KNNInputs over DerivedFields) that is invalid under the
// default invalidValueTreatment, returnInvalid, makes every record an invalid
// result: the document loads, evaluate throws InvalidValueException and
// validate is false, also for a valid input (JPMML 1.7.7 loads it and fails
// every evaluation: Field "x" cannot accept invalid value 11.0). asIs keeps
// the cell and scores. An AnomalyDetectionModel clusterMeanDist record that
// the ClusteringModel's MiningSchema finds invalid is an invalid result and
// does not validate (it used to be scored with the invalid value).
static void prepare_results() {
  const auto knn = [](const std::string& attrs) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double">
      <Interval closure="closedClosed" leftMargin="0" rightMargin="10"/>
    </DataField>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <NearestNeighborModel functionName="regression" numberOfNeighbors="1" continuousScoringMethod="average">
    <MiningSchema><MiningField name="x")" + attrs + R"(/><MiningField name="y" usageType="target"/></MiningSchema>
    <LocalTransformations>
      <DerivedField name="dx" optype="continuous" dataType="double">
        <Apply function="*"><FieldRef field="x"/><Constant>2</Constant></Apply>
      </DerivedField>
    </LocalTransformations>
    <TrainingInstances>
      <InstanceFields><InstanceField field="x" column="x"/><InstanceField field="y" column="y"/></InstanceFields>
      <InlineTable>
        <row><x>1</x><y>1</y></row><row><x>11</x><y>2</y></row><row><x>4</x><y>4</y></row>
      </InlineTable>
    </TrainingInstances>
    <ComparisonMeasure kind="distance"><euclidean/></ComparisonMeasure>
    <KNNInputs><KNNInput field="dx"/></KNNInputs>
  </NearestNeighborModel>
</PMML>)";
  };
  const cpmml::Input valid{{"x", "9"}};
  {
    cpmml::Model model = load(knn(""));
    CHECK(throws<cpmml::InvalidValueException>([&] { model.evaluate(valid); }));
    CHECK(!model.validate(valid));
  }
  {
    cpmml::Model model = load(knn(R"( invalidValueTreatment="asIs")"));
    CHECK(model.evaluate(valid).as_double() == 2.0);
    CHECK(model.validate(valid));
  }
  // Only a cell that reaches a KNNInput is an input of the computation: a
  // column u (a MiningField with an Interval, the default treatment) whose
  // cell 50 is invalid leaves every record valid when no KNNInput reads it,
  // directly or through a DerivedField (JPMML 1.7.7 alike when nothing reads
  // u: 1.0 and 4.0; it fails every record when a DerivedField no KNNInput
  // reads does, D65), and fails every record when the KNNInput reads it.
  const auto knn_u = [](const std::string& dx, const std::string& extra) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double">
      <Interval closure="closedClosed" leftMargin="0" rightMargin="10"/>
    </DataField>
    <DataField name="y" optype="continuous" dataType="double"/>
    <DataField name="u" optype="continuous" dataType="double">
      <Interval closure="closedClosed" leftMargin="0" rightMargin="10"/>
    </DataField>
  </DataDictionary>
  <NearestNeighborModel functionName="regression" numberOfNeighbors="1" continuousScoringMethod="average">
    <MiningSchema>
      <MiningField name="x"/><MiningField name="u"/><MiningField name="y" usageType="target"/>
    </MiningSchema>
    <LocalTransformations>
      <DerivedField name="dx" optype="continuous" dataType="double">)" + dx + R"(</DerivedField>)" + extra + R"(
    </LocalTransformations>
    <TrainingInstances>
      <InstanceFields>
        <InstanceField field="x" column="x"/><InstanceField field="y" column="y"/><InstanceField field="u" column="u"/>
      </InstanceFields>
      <InlineTable>
        <row><x>1</x><y>1</y><u>50</u></row><row><x>3</x><y>2</y><u>1</u></row><row><x>4</x><y>4</y><u>1</u></row>
      </InlineTable>
    </TrainingInstances>
    <ComparisonMeasure kind="distance"><euclidean/></ComparisonMeasure>
    <KNNInputs><KNNInput field="dx"/></KNNInputs>
  </NearestNeighborModel>
</PMML>)";
  };
  const std::string twice_x = R"(<Apply function="*"><FieldRef field="x"/><Constant>2</Constant></Apply>)";
  const std::string side =
      R"(<DerivedField name="du" optype="continuous" dataType="double">)"
      R"(<Apply function="*"><FieldRef field="u"/><Constant>2</Constant></Apply></DerivedField>)";
  const cpmml::Input low{{"x", "1"}, {"u", "1"}};
  const cpmml::Input high{{"x", "9"}, {"u", "1"}};
  for (const auto& extra : {std::string(), side}) {
    cpmml::Model model = load(knn_u(twice_x, extra));
    CHECK(model.evaluate(low).as_double() == 1.0);
    CHECK(model.evaluate(high).as_double() == 4.0);
    CHECK(model.validate(high));
  }
  {
    cpmml::Model model = load(knn_u(R"(<Apply function="+"><FieldRef field="x"/>)"
                                    R"(<Apply function="*"><FieldRef field="u"/><Constant>0</Constant></Apply></Apply>)",
                                    ""));
    CHECK(throws<cpmml::InvalidValueException>([&] { model.evaluate(low); }));
    CHECK(!model.validate(low));
  }
  const std::string anomaly = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double">
      <Interval closure="closedClosed" leftMargin="-10" rightMargin="10"/>
    </DataField>
    <DataField name="z" optype="continuous" dataType="double"/>
    <DataField name="a" optype="continuous" dataType="double"/>
  </DataDictionary>
  <AnomalyDetectionModel functionName="regression" algorithmType="clusterMeanDist">
    <MiningSchema>
      <MiningField name="x" invalidValueTreatment="asIs"/><MiningField name="z"/>
      <MiningField name="a" usageType="predicted"/>
    </MiningSchema>
    <ClusteringModel functionName="clustering" modelClass="centerBased" numberOfClusters="1">
      <MiningSchema>
        <MiningField name="x"/><MiningField name="z"/><MiningField name="a" usageType="predicted"/>
      </MiningSchema>
      <ComparisonMeasure kind="distance"><cityBlock/></ComparisonMeasure>
      <ClusteringField field="x"/><ClusteringField field="z"/>
      <Cluster id="1"><Array n="2" type="real">0 0</Array></Cluster>
    </ClusteringModel>
    <MeanClusterDistances><Array n="1" type="real">2</Array></MeanClusterDistances>
  </AnomalyDetectionModel>
</PMML>)";
  {
    cpmml::Model model = load(anomaly);
    const cpmml::Input ok{{"x", "1"}, {"z", "1"}};
    const cpmml::Input bad{{"x", "20"}, {"z", "1"}};
    CHECK(model.evaluate(ok).as_double() == 1.0);
    CHECK(model.validate(ok));
    CHECK(throws<cpmml::InvalidValueException>([&] { model.evaluate(bad); }));
    CHECK(!model.validate(bad));
  }
}

// P6.8 (B39): a NaN Value is no member of the field's valid or invalid
// Value set (it broke the ordering of its std::set<double>), and NaN inputs
// are decided by DataField::nan_valid. The default invalidValueTreatment,
// returnInvalid, makes an invalid value an invalid record.
static void nan_value_lists() {
  const auto document = [](const std::string& values) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double">)" +
           values + R"(</DataField>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <RegressionModel functionName="regression">
    <MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>
    <RegressionTable intercept="1"><NumericPredictor name="x" coefficient="1"/></RegressionTable>
  </RegressionModel>
</PMML>)";
  };
  const auto x = [](const std::string& v) {
    cpmml::Input input;
    input["x"] = v;
    return input;
  };
  // Valid Values NaN only: NaN is valid, every other value invalid
  // (DataDictionary.html: "Invalid value: The input value is not missing but
  // it does not belong to a certain value range").
  {
    cpmml::Model model = load(document(R"(<Value value="NaN"/>)"));
    CHECK(std::isnan(model.evaluate(x("NaN")).as_double()));
    for (const char* v : {"1", "0", "-4", "1e300"})
      CHECK(throws<cpmml::InvalidValueException>([&] { model.evaluate(x(v)); }));
  }
  // Valid Values NaN, then 1: 1 and NaN are valid, 2, 0.5, -4 are not.
  {
    cpmml::Model model = load(document(R"(<Value value="NaN"/><Value value="1"/>)"));
    CHECK(model.evaluate(x("1")).as_double() == 2);
    CHECK(std::isnan(model.evaluate(x("NaN")).as_double()));
    for (const char* v : {"2", "0.5", "-4", "100"})
      CHECK(throws<cpmml::InvalidValueException>([&] { model.evaluate(x(v)); }));
  }
  // An invalid Value NaN alone: NaN is invalid, every other value valid.
  {
    cpmml::Model model = load(document(R"(<Value value="NaN" property="invalid"/>)"));
    CHECK(throws<cpmml::InvalidValueException>([&] { model.evaluate(x("NaN")); }));
    CHECK(model.evaluate(x("1")).as_double() == 2);
    CHECK(model.evaluate(x("-4")).as_double() == -3);
  }
  // Invalid Values NaN and 5: both invalid, 1 valid.
  {
    cpmml::Model model = load(document(R"(<Value value="NaN" property="invalid"/><Value value="5" property="invalid"/>)"));
    CHECK(throws<cpmml::InvalidValueException>([&] { model.evaluate(x("NaN")); }));
    CHECK(throws<cpmml::InvalidValueException>([&] { model.evaluate(x("5")); }));
    CHECK(model.evaluate(x("1")).as_double() == 2);
  }
}

// ---- P6.15: a DataField Value that is no value of its dataType -------------
//
// DataDictionary.html: "The dataType reuses names and semantics of atomic
// types in XML Schema". A valid Value outside the type is a load error
// naming the field, the Value and the declared type ("If a categorical or
// ordinal field contains at least one Value element where the value of
// property is valid, then the set of Value elements completely defines the
// set of valid values"; D56); before P6.15 an integer field's said "is not a
// valid double". An invalid one is no value of the field and the document
// loads (the binder warns, W-VALUE-NOT-OF-TYPE): it makes no input invalid,
// and an input of its text is malformed, invalid anyway (B68). A missing
// marker of that text is a marker of text, as before (§2.8).
static void datafield_value_not_of_type() {
  const auto document = [](const std::string& type, const std::string& optype, const std::string& values,
                           const std::string& mining = "") {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="x" optype=")" +
           optype + R"(" dataType=")" + type + R"(">)" + values + R"(</DataField>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <RegressionModel functionName="regression">
    <MiningSchema><MiningField name="x")" +
           mining + R"(/><MiningField name="y" usageType="target"/></MiningSchema>
    <Output><OutputField name="t" dataType="string" feature="transformedValue"><FieldRef field="x"/></OutputField></Output>
    <RegressionTable intercept="1"/>
  </RegressionModel>
</PMML>)";
  };
  const auto message = [](const std::string& type, const std::string& text) {
    return "E-VALUE-MALFORMED: Value in DataField \"x\": Value@value=\"" + text + "\" of " + type +
           " field \"x\" is not a value of that type (DataDictionary.html: \"The dataType reuses names and semantics "
           "of atomic types in XML Schema\")";
  };
  CHECK(load_error(document("integer", "ordinal", R"(<Value value="3"/><Value value="abc"/><Value value="2"/>)")) ==
        message("integer", "abc"));
  CHECK(load_error(document("integer", "categorical", R"(<Value value="abc"/>)")) == message("integer", "abc"));
  CHECK(load_error(document("double", "categorical", R"(<Value value="1.5"/><Value value="abc"/>)")) ==
        message("double", "abc"));
  CHECK(load_error(document("float", "ordinal", R"(<Value value="1.5"/><Value value="1,5"/>)")) ==
        message("float", "1,5"));
  CHECK(load_error(document("boolean", "categorical", R"(<Value value="true"/><Value value="TRUE"/>)")) ==
        message("boolean", "TRUE"));
  // A Value that is a double literal on an integer field is one (§3.4 rule 2,
  // D22), as before.
  CHECK(load_error(document("integer", "categorical", R"(<Value value="4.0"/>)")).empty());
  // The other readers of document text in a field's type name it too: a
  // MiningField replacement on an integer field.
  CHECK(contains(load_error(document("integer", "continuous", "", R"( missingValueReplacement="abc")")),
                 "\"abc\" is not a valid integer"));
  const auto out = [](const cpmml::Model& model, const std::string& x) {
    cpmml::Input in;
    in["x"] = x;
    const auto o = model.evaluate(in).str_outputs();
    const auto it = o.find("t");
    return it == o.end() ? std::string("none") : it->second;
  };
  // Invalid Values abc (no integer) and 4: the document loads; 4 is invalid,
  // abc is malformed, so invalid; 3 is valid.
  {
    const std::string d = document("integer", "categorical",
                                   R"(<Value value="abc" property="invalid"/><Value value="4" property="invalid"/>)",
                                   R"( invalidValueTreatment="asMissing")");
    CHECK(load_error(d).empty());
    const cpmml::Model model = load(d);
    CHECK(out(model, "3") == "3" && out(model, "4") == "none" && out(model, "abc") == "none");
    const cpmml::Model strict =
        load(document("integer", "categorical", R"(<Value value="abc" property="invalid"/>)"));
    CHECK(out(strict, "7") == "7");
    CHECK(throws<cpmml::InvalidValueException>([&] { out(strict, "abc"); }));
  }
  // The invalid Value alone takes no value out: every boolean is valid.
  {
    const cpmml::Model model = load(document("boolean", "categorical", R"(<Value value="maybe" property="invalid"/>)"));
    CHECK(out(model, "true") == "true" && out(model, "false") == "false" && out(model, "0") == "false");
    CHECK(throws<cpmml::InvalidValueException>([&] { out(model, "maybe"); }));
  }
  // A missing marker abc on an integer field matches its text (§2.8).
  {
    const cpmml::Model model = load(document("integer", "continuous", R"(<Value value="abc" property="missing"/>)"));
    CHECK(out(model, "abc") == "none" && out(model, "5") == "5");
  }
}

// P6.20 (B72). XML 1.0 §3.1: "content ::= CharData? ((element | Reference |
// CDSect | PI | Comment) CharData?)*"; §2.5 comments and §2.6 PIs "are not
// part of the document's character data"; §2.7 a CDATA section's content is
// character data. The base build read the first text node only (pugixml
// child_value()/text()): "1<!-- c -->2" was 1. JPMML 1.7.7 reads the whole
// text (probed: 12, "a |" for "a<!-- c --> " concat "|", " a |" for
// " <![CDATA[a]]> ", NumberFormatException "1 2" for a double
// "1<!-- c --> <!-- c -->2").
static void text_content() {
  using cpmml::xml::Blanks;
  using cpmml::xml::TextContent;
  // The reader alone, on a document parsed with the engine's flags.
  const auto read = [](const std::string& body, Blanks blanks, bool full) {
    const std::string text = "<?xml version=\"1.0\"?><R><E>" + body + "</E></R>";
    pugi::xml_document doc;
    if (!doc.load_buffer(text.data(), text.size())) return std::string("PARSE");
    if (!full) return cpmml::xml::text(doc.child("R").child("E"), blanks);
    const TextContent t(text, doc);
    const TextContent::Active active(t);
    return cpmml::xml::text(doc.child("R").child("E"), blanks);
  };
  for (const bool full : {false, true}) {
    CHECK(read("12", Blanks::Drop, full) == "12");
    CHECK(read("1<!-- c -->2", Blanks::Drop, full) == "12");
    CHECK(read("1<?pi x?>2", Blanks::Drop, full) == "12");
    CHECK(read("<![CDATA[1]]>2", Blanks::Drop, full) == "12");
    CHECK(read("a<![CDATA[ <b> ]]>c", Blanks::Drop, full) == "a <b> c");
    CHECK(read("1<!-- c -->2<!-- c -->3", Blanks::Drop, full) == "123");
    CHECK(read("", Blanks::Drop, full).empty());
    CHECK(read("<!-- c -->", Blanks::Keep, full).empty());
  }
  // A piece that is only blanks, next to a comment, a PI or a CDATA
  // section, is dropped by the parse (the engine's flags); TextContent
  // gives it back.
  CHECK(read("1<!-- c --> <!-- c -->2", Blanks::Drop, false) == "12");
  CHECK(read("1<!-- c --> <!-- c -->2", Blanks::Drop, true) == "1 2");
  CHECK(read("a<!-- c --> ", Blanks::Drop, true) == "a ");
  CHECK(read(" <?pi x?>a", Blanks::Drop, true) == " a");
  CHECK(read(" <![CDATA[a]]> ", Blanks::Drop, true) == " a ");
  // Blank-only content reads as it does unsplit: none for a reader
  // (`<x>  </x>`, D54), the blanks for a Constant (P2.3); a CDATA section
  // is never dropped.
  CHECK(read("<!-- c -->  ", Blanks::Drop, true).empty());
  CHECK(read("<!-- c -->  ", Blanks::Keep, true) == "  ");
  CHECK(read(" <![CDATA[ ]]>", Blanks::Drop, true) == "  ");
  // An element with element children is not a text a reader reads; an
  // element nested in a split one is found by position.
  {
    const std::string text = "<R><!-- c --><A><B>1<!-- c --> <!-- c -->2</B></A><A>3<!-- c --> 4</A></R>";
    pugi::xml_document doc;
    CHECK(doc.load_buffer(text.data(), text.size()));
    const TextContent t(text, doc);
    const TextContent::Active active(t);
    CHECK(cpmml::xml::text(doc.child("R").child("A").child("B")) == "1 2");
    CHECK(cpmml::xml::text(doc.child("R").child("A").next_sibling("A")) == "3 4");
    CHECK(XmlNode(doc.child("R").child("A").child("B")).value() == "1 2");
  }
  // Whether a document may hold a split at all (the only ones parsed again).
  CHECK(!TextContent::may_split("<?xml version=\"1.0\"?><R><E>1</E></R>"));
  CHECK(!TextContent::may_split("<R a=\"!?\"><E>a ? b ! c</E></R>"));
  CHECK(TextContent::may_split("<R><!-- c --></R>"));
  CHECK(TextContent::may_split("<R><![CDATA[x]]></R>"));
  CHECK(TextContent::may_split("<?xml version=\"1.0\"?><R><?pi?></R>"));
  CHECK(TextContent::may_split(std::string("\xFF\xFE<\0R\0", 6)));

  // The engine: a Constant, an untyped Constant, a MapValues cell.
  const auto x = [](const std::string& derived) {
    return load(typed_doc(R"(<DerivedField name="x" optype="continuous" dataType="double">)" + derived +
                              "</DerivedField>",
                          R"(<NumericPredictor name="x" coefficient="1"/>)"))
        .evaluate(cpmml::Input{})
        .as_double();
  };
  CHECK(x(R"(<Constant dataType="double">1<!-- c -->2</Constant>)") == 12);
  CHECK(x(R"(<Constant dataType="double"><![CDATA[1]]>2</Constant>)") == 12);
  CHECK(x(R"(<Constant>1<?pi x?>.5</Constant>)") == 1.5);
  CHECK(x(R"(<Constant dataType="double">1<!-- c --><!-- c -->2</Constant>)") == 12);
  {
    const cpmml::Model model = load(typed_doc(
        R"(<DerivedField name="x" optype="continuous" dataType="double"><MapValues outputColumn="o" dataType="double" defaultValue="0"><FieldColumnPair field="s" column="k"/><InlineTable><row><k>a<!-- c -->b</k><o>1<!-- c -->2</o></row></InlineTable></MapValues></DerivedField>)",
        R"(<NumericPredictor name="x" coefficient="1"/>)"));
    CHECK(model.evaluate(cpmml::Input{{"s", "ab"}}).as_double() == 12);
    CHECK(model.evaluate(cpmml::Input{{"s", "a"}}).as_double() == 0);
  }
  // "1 2" is no xs:double: the load fails as for any malformed Constant
  // (the base build read 1; JPMML: NumberFormatException "1 2").
  CHECK(contains(load_error(typed_doc(
                     R"(<DerivedField name="x" optype="continuous" dataType="double"><Constant dataType="double">1<!-- c --> <!-- c -->2</Constant></DerivedField>)")),
                 "E-VALUE-MALFORMED"));
  CHECK(contains(load_error(typed_doc(
                     R"(<DerivedField name="x" optype="continuous" dataType="integer"><Constant dataType="integer">1<!-- c -->x</Constant></DerivedField>)")),
                 "E-VALUE-MALFORMED"));
  // A Constant's blanks are its content (P2.3), split or not: a double's
  // " " is malformed, whether written " " or " <!-- c -->".
  CHECK(contains(load_error(typed_doc(
                     R"(<DerivedField name="x" optype="continuous" dataType="double"><Constant dataType="double"> </Constant></DerivedField>)")),
                 "E-VALUE-MALFORMED"));
  CHECK(contains(load_error(typed_doc(
                     R"(<DerivedField name="x" optype="continuous" dataType="double"><Constant dataType="double"> <!-- c --></Constant></DerivedField>)")),
                 "E-VALUE-MALFORMED"));

  // The binder in report mode reads the same text.
  const auto report = [](const std::string& derived) {
    const cpmml::bind::Binder binder(typed_doc(derived));
    std::string all;
    for (const auto& d : binder.diagnostics().all()) all += std::string(d.code) + " ";
    return all;
  };
  CHECK(contains(report(R"(<DerivedField name="x" optype="continuous" dataType="integer"><Constant dataType="integer">1<!-- c -->x</Constant></DerivedField>)"),
                 "E-VALUE-MALFORMED"));
  CHECK(contains(report(R"(<DerivedField name="x" optype="continuous" dataType="double"><Constant dataType="double">1<!-- c --> <!-- c -->2</Constant></DerivedField>)"),
                 "E-VALUE-MALFORMED"));
  CHECK(!contains(report(R"(<DerivedField name="x" optype="continuous" dataType="double"><Constant dataType="double">1<!-- c -->2</Constant></DerivedField>)"),
                  "E-VALUE-MALFORMED"));
}

// Design item P6.6b: a document category value of a categorical string input
// with trailing XML blanks is read without them, as the input is (the
// fixtures fix_document_category_trailing_blanks* cover spaces and tabs; a
// fixture's CSV cannot carry LF or CR, and an attribute can carry them only
// as character references, XML 1.0 §3.3.3). A no-break space is no XML blank:
// kept. An ordinal field keeps its Values as written.
static void document_category_blanks() {
  const cpmml::Model model = load(R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="c" optype="categorical" dataType="string">
      <Value value="a&#10;"/><Value value="b&#13;&#10;"/><Value value="n&#xA0;"/><Value value="NA&#9;&#10;" property="missing"/>
    </DataField>
    <DataField name="o" optype="ordinal" dataType="string"><Value value="lo&#10;"/></DataField>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <TransformationDictionary>
    <DerivedField name="d" optype="categorical" dataType="string"><FieldRef field="c"/></DerivedField>
  </TransformationDictionary>
  <RegressionModel functionName="regression">
    <MiningSchema>
      <MiningField name="c" missingValueReplacement="b"/><MiningField name="o" invalidValueTreatment="asMissing"/>
      <MiningField name="y" usageType="target"/>
    </MiningSchema>
    <Output>
      <OutputField name="o_nd" optype="continuous" dataType="double" feature="transformedValue"><NormDiscrete field="d" value="a "/></OutputField>
      <OutputField name="o_ndc" optype="continuous" dataType="double" feature="transformedValue"><NormDiscrete field="c" value="a "/></OutputField>
      <OutputField name="o_eq" optype="continuous" dataType="double" feature="transformedValue"><Apply function="if"><Apply function="equal"><FieldRef field="c"/><Constant>a&#13;&#10;</Constant></Apply><Constant>1</Constant><Constant>0</Constant></Apply></OutputField>
      <OutputField name="o_eqo" optype="continuous" dataType="double" feature="transformedValue"><Apply function="if"><Apply function="equal"><FieldRef field="o"/><Constant>lo&#10;</Constant></Apply><Constant>1</Constant><Constant>0</Constant></Apply></OutputField>
    </Output>
    <RegressionTable intercept="0">
      <CategoricalPredictor name="c" value="a&#13;" coefficient="1"/><CategoricalPredictor name="c" value="b &#10;" coefficient="2"/>
      <CategoricalPredictor name="c" value="n&#xA0;" coefficient="4"/>
      <CategoricalPredictor name="o" value="lo&#10;" coefficient="10"/>
    </RegressionTable>
  </RegressionModel>
</PMML>)");
  const auto score = [&](const std::string& c, const std::string& o) {
    cpmml::Input in;
    in["c"] = c;
    in["o"] = o;
    return model.evaluate(in).as_double();
  };
  CHECK(score("a", "x") == 1);
  CHECK(score("a\r\n", "x") == 1);
  CHECK(score("b", "x") == 2);
  CHECK(score("b \n", "x") == 2);
  CHECK(score("NA", "x") == 2);  // the marker NA, replaced by b
  CHECK(score("NA\t", "x") == 2);
  CHECK(score("n\xc2\xa0", "x") == 4);  // NBSP kept on both sides
  CHECK(throws<cpmml::InvalidValueException>([&] { score("n", "x"); }));
  CHECK(score("a", "lo\n") == 11);  // ordinal: kept as written
  CHECK(score("a", "lo") == 1);     // "lo" is no Value of o: asMissing
  // Decided 2026-11-21 (h): d, a DerivedField declared categorical string,
  // is a categorical string field, so a value compared with it is read
  // without its trailing blanks as against an input (the second P6.6b
  // attempt kept it): d = FieldRef(c) is "a" for the input "a ", and
  // NormDiscrete d "a " is 1, as over c.
  cpmml::Input in;
  in["c"] = std::string("a ");
  in["o"] = std::string("x");
  const auto out = model.evaluate(in).num_outputs();
  CHECK(out.at("o_nd") == 1);
  CHECK(out.at("o_ndc") == 1);
  // Decided 2026-11-21 after P6.13 (g): a Constant compared with the
  // categorical string input c is read without its trailing blanks (CR LF
  // here, which a fixture cannot carry); compared with the ordinal o, kept
  // (o's input "lo\n" is its Value as written, so only the Constant as
  // written equals it).
  CHECK(out.at("o_eq") == 1);
  in["o"] = std::string("lo\n");
  CHECK(model.evaluate(in).num_outputs().at("o_eqo") == 1);
  in["o"] = std::string("x");
  in["c"] = std::string("a");
  CHECK(model.evaluate(in).num_outputs().at("o_eq") == 1);
}

// P6.23: a NaiveBayesModel TargetValueStat's distribution. NaiveBayes.html,
// TargetValueStats: "For Bayes models, these are restricted to Gaussian and
// Poisson distributions"; any other (UniformDistribution, AnyDistribution) or
// none (pmml-4-4.xsd: CONTINUOUS-DISTRIBUTION-TYPES minOccurs="1") is a load
// error naming it, never an input left out of the posterior, and so is a
// Poisson mean that is not a positive number ("a Poisson distribution with
// mean μ").
static std::string bayes_stats(const std::string& stat_a,
                               const std::string& stat_b = R"(<PoissonDistribution mean="6"/>)") {
  return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="k" optype="continuous" dataType="integer"/>
    <DataField name="y" optype="categorical" dataType="string"><Value value="A"/><Value value="B"/></DataField>
  </DataDictionary>
  <NaiveBayesModel functionName="classification" threshold="0.001">
    <MiningSchema><MiningField name="k"/><MiningField name="y" usageType="target"/></MiningSchema>
    <BayesInputs><BayesInput fieldName="k"><TargetValueStats>
      <TargetValueStat value="A">)" +
         stat_a + R"(</TargetValueStat>
      <TargetValueStat value="B">)" +
         stat_b + R"(</TargetValueStat>
    </TargetValueStats></BayesInput></BayesInputs>
    <BayesOutput fieldName="y"><TargetValueCounts><TargetValueCount value="A" count="10"/><TargetValueCount value="B" count="30"/></TargetValueCounts></BayesOutput>
  </NaiveBayesModel>
</PMML>)";
}

static void naivebayes_distributions() {
  CHECK(load_error(bayes_stats(R"(<PoissonDistribution mean="2"/>)")).empty());
  CHECK(load_error(bayes_stats(R"(<GaussianDistribution mean="2" variance="4"/>)")).empty());
  CHECK(load_error(bayes_stats(R"(<Extension name="e" value="x"/><PoissonDistribution mean="2"/>)")).empty());
  const std::string uniform = load_error(bayes_stats(R"(<UniformDistribution lower="0" upper="4"/>)"));
  CHECK(contains(uniform, "TargetValueStat \"A\"") && contains(uniform, "UniformDistribution is not allowed"));
  CHECK(contains(load_error(bayes_stats(R"(<AnyDistribution mean="2" variance="4"/>)")),
                 "AnyDistribution is not allowed"));
  CHECK(contains(load_error(bayes_stats("")), "has no distribution"));
  CHECK(contains(load_error(bayes_stats(R"(<Extension name="e" value="x"/>)")), "has no distribution"));
  // pmml-4-4.xsd: Extension* then exactly one CONTINUOUS-DISTRIBUTION-TYPES
  // element, so nothing may follow the distribution: neither an unsupported
  // kind (JPMML 1.7.7: MisplacedElementException), nor a second distribution
  // (JPMML 1.7.7 scores with the last one), nor an Extension.
  const std::string after = load_error(
      bayes_stats(R"(<GaussianDistribution mean="2" variance="4"/><UniformDistribution lower="0" upper="4"/>)"));
  CHECK(contains(after, "TargetValueStat \"A\"") &&
        contains(after, "UniformDistribution after its GaussianDistribution"));
  CHECK(contains(load_error(bayes_stats(R"(<PoissonDistribution mean="2"/><PoissonDistribution mean="9"/>)")),
                 "PoissonDistribution after its PoissonDistribution"));
  CHECK(contains(load_error(bayes_stats(R"(<PoissonDistribution mean="2"/><Extension name="e" value="x"/>)")),
                 "Extension after its PoissonDistribution"));
  for (const char* mean : {"0", "-2", "INF", "NaN"})
    CHECK(contains(load_error(bayes_stats(std::string(R"(<PoissonDistribution mean=")") + mean + R"("/>)")),
                   "is not a finite positive number"));
  // Scored: k = 1 under Poisson(2) and Poisson(6), priors 10 and 30 (JPMML
  // 1.7.7: 0.8584864497582141; base: the prior 0.25, the input left out).
  const std::string path = write_document(bayes_stats(R"(<PoissonDistribution mean="2"/>)"));
  cpmml::Model model(path, false);
  std::remove(path.c_str());
  cpmml::Input in;
  in["k"] = std::string("1");
  const auto probs = model.evaluate(in).distribution();
  CHECK(std::fabs(probs.at("A") - 0.8584864497582141) < 1e-12);
  // Counts above 170 (Stirling's series) against a Gaussian of the other
  // class, so that log x! does not cancel out, to a tolerance pmml_tester's
  // relative 1e-3 does not reach (JPMML 1.7.7, fix_nb_poisson rows n = 310,
  // 330).
  const std::string big = write_document(
      bayes_stats(R"(<GaussianDistribution mean="300" variance="900"/>)", R"(<PoissonDistribution mean="310"/>)"));
  cpmml::Model big_model(big, false);
  std::remove(big.c_str());
  for (const auto& [k, p_a] : {std::pair<const char*, double>{"310", 0.1561957826929602}, {"330", 0.1872022060759391}}) {
    in["k"] = std::string(k);
    CHECK(std::fabs(big_model.evaluate(in).distribution().at("A") - p_a) < 1e-12);
  }
  // Counts near 1e6 (Poisson(1e6) and Poisson(1.001e6), a threshold the
  // densities stay above): Stirling's series without rounding that grows with
  // x, to a relative 1e-12 (JPMML 1.7.7; a 60-digit reference agrees to 4e-14;
  // x (log(μ/x) + 1) - μ - tail missed it by 1.1e-10).
  std::string huge = bayes_stats(R"(<PoissonDistribution mean="1e6"/>)", R"(<PoissonDistribution mean="1.001e6"/>)");
  huge.replace(huge.find(R"(threshold="0.001")"), 17, R"(threshold="1e-300")");
  const std::string huge_path = write_document(huge);
  cpmml::Model huge_model(huge_path, false);
  std::remove(huge_path.c_str());
  for (const auto& [k, p_a] :
       {std::pair<const char*, double>{"999000", 0.5988209881223777}, {"1002000", 0.06927072686173513}}) {
    in["k"] = std::string(k);
    CHECK(std::fabs(huge_model.evaluate(in).distribution().at("A") - p_a) < 1e-12 * p_a);
  }
}

// Design item P6.31 (B85, B86; D70, D71). NaiveBayes.html: TargetValueStats
// "lists for each value Tk of the target field, the statistical measures of
// the joint distribution of that predictor field", one distribution per
// class, so a second TargetValueStat of a class is a load error
// (E-KEY-DUPLICATE; base kept the last one, JPMML 1.7.7 multiplies both). A
// TargetValueStat of no BayesOutput class is not read: "a TargetValueCount
// whose count is zero may be omitted", so the class has the prior 0 (JPMML
// 1.7.7 makes it a class with no prior factor); the binder warns
// (W-BAYES-CLASS-UNKNOWN, bind_report).
static void naivebayes_stat_classes() {
  const auto doc = [](const std::string& stats) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="k" optype="continuous" dataType="integer"/>
    <DataField name="y" optype="categorical" dataType="string"><Value value="A"/><Value value="B"/><Value value="C"/></DataField>
  </DataDictionary>
  <NaiveBayesModel functionName="classification" threshold="0.001">
    <MiningSchema><MiningField name="k"/><MiningField name="y" usageType="target"/></MiningSchema>
    <BayesInputs><BayesInput fieldName="k"><TargetValueStats>
      <TargetValueStat value="A"><PoissonDistribution mean="2"/></TargetValueStat>
      <TargetValueStat value="B"><PoissonDistribution mean="6"/></TargetValueStat>)" +
           stats + R"(
    </TargetValueStats></BayesInput></BayesInputs>
    <BayesOutput fieldName="y"><TargetValueCounts><TargetValueCount value="A" count="10"/><TargetValueCount value="B" count="30"/></TargetValueCounts></BayesOutput>
  </NaiveBayesModel>
</PMML>)";
  };
  const auto stat = [](const std::string& cls, const std::string& dist) {
    return "<TargetValueStat value=\"" + cls + "\">" + dist + "</TargetValueStat>";
  };
  const std::string poisson3 = R"(<PoissonDistribution mean="3"/>)";
  // A class twice: same distribution kind, another kind, a class of no count.
  const std::string dup = load_error(doc(stat("A", poisson3)));
  CHECK(contains(dup, "E-KEY-DUPLICATE") && contains(dup, "BayesInput \"k\" has two TargetValueStats for class \"A\""));
  CHECK(contains(load_error(doc(stat("B", R"(<GaussianDistribution mean="1" variance="4"/>)"))),
                 "two TargetValueStats for class \"B\""));
  CHECK(contains(load_error(doc(stat("Z", poisson3) + stat("Z", poisson3))), "two TargetValueStats for class \"Z\""));
  // Two texts read as one class (P6.28's guard, D69): still its message.
  CHECK(contains(load_error(doc(stat("A ", poisson3))), "E-KEY-DUPLICATE"));
  // A class of no count, a target Value (C) or none (Z): not read; k = 1 is
  // scored as without it (0.8584864497582141, JPMML 1.7.7 on the document
  // without it; JPMML on the document with C or Z under Poisson(9):
  // 0.8581841310210889, the class given no prior factor).
  for (const char* cls : {"C", "Z"}) {
    const std::string path = write_document(doc(stat(cls, R"(<PoissonDistribution mean="9"/>)")));
    cpmml::Model model(path, false);
    std::remove(path.c_str());
    cpmml::Input in;
    in["k"] = std::string("1");
    const auto probs = model.evaluate(in).distribution();
    CHECK(probs.size() == 2 && !probs.count(cls));
    CHECK(std::fabs(probs.at("A") - 0.8584864497582141) < 1e-12);
  }
  // Its distribution is still read: one the spec does not allow is a load
  // error (JPMML 1.7.7 too).
  CHECK(contains(load_error(doc(stat("Z", R"(<UniformDistribution lower="0" upper="4"/>)"))),
                 "UniformDistribution is not allowed"));
}

// Design item P6.34 (B96, B97, B98; D80, D81, D82). NaiveBayes.html: "An
// element TargetValueCounts lists, for each value Ti of the target field, the
// number of occurrences of that target value in the training data, i.e.
// count[Ti]"; "For each discrete predictor field Ii, for each value Iij of
// that field, an element PairCounts lists, for each value Tk of the target
// field, the number of occurrences of that predictor value jointly with that
// target value, i.e. count[IijTk]". One count per class, one PairCounts per
// value, so a class listed twice in the BayesOutput (B96) or in a PairCounts
// (B97), and two PairCounts of one value (B98), are load errors
// (E-KEY-DUPLICATE). Bases 410e950 and ba76dba loaded them: the BayesOutput's
// class twice as two classes (probabilities not summing to 1), the others
// keeping the last count. JPMML 1.7.7 multiplies the BayesOutput counts
// (A 10, B 12, A 5: the prior of A is 50/62), multiplies the conditional
// probabilities of a PairCounts' class twice (A 3 and A 7 under u:
// (3/17)(7/17)), and reads the first of two PairCounts of a value while
// adding both to the class totals.
static void naivebayes_duplicate_counts() {
  const auto doc = [](const std::string& s_type, const std::string& pairs, const std::string& output) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="s" )" +
           s_type + R"(
    <DataField name="y" optype="categorical" dataType="string"><Value value="A"/><Value value="B"/></DataField>
  </DataDictionary>
  <NaiveBayesModel functionName="classification" threshold="0.001">
    <MiningSchema><MiningField name="s"/><MiningField name="y" usageType="target"/></MiningSchema>
    <BayesInputs><BayesInput fieldName="s">)" +
           pairs + R"(</BayesInput></BayesInputs>
    <BayesOutput fieldName="y"><TargetValueCounts>)" +
           output + R"(</TargetValueCounts></BayesOutput>
  </NaiveBayesModel>
</PMML>)";
  };
  const auto tvc = [](const std::string& cls, const std::string& count) {
    return "<TargetValueCount value=\"" + cls + "\" count=\"" + count + "\"/>";
  };
  const auto pc = [](const std::string& value, const std::string& counts) {
    return "<PairCounts value=\"" + value + "\"><TargetValueCounts>" + counts + "</TargetValueCounts></PairCounts>";
  };
  const std::string str = R"(optype="categorical" dataType="string"><Value value="u"/><Value value="v"/></DataField>)";
  const std::string integer = R"(optype="categorical" dataType="integer"/>)";
  const std::string dbl = R"(optype="categorical" dataType="double"/>)";
  const std::string out = tvc("A", "10") + tvc("B", "12");
  const std::string pairs = pc("u", tvc("A", "3") + tvc("B", "5")) + pc("v", tvc("A", "7") + tvc("B", "7"));

  // The document without a duplicate loads and scores JPMML 1.7.7's P(A)
  // (probe p6i/p6_34_naivebayes_duplicate_counts/probe/base.pmml): u 0.375,
  // v 0.5.
  {
    const std::string path = write_document(doc(str, pairs, out));
    cpmml::Model model(path, false);
    std::remove(path.c_str());
    cpmml::Input in;
    for (const auto& [s, p_a] : {std::pair<const char*, double>{"u", 0.375}, {"v", 0.5}}) {
      in["s"] = std::string(s);
      CHECK(std::fabs(model.evaluate(in).distribution().at("A") - p_a) < 1e-12);
    }
  }

  // B96: the BayesOutput lists a class twice (JPMML: P(A | u) 0.75, the
  // counts multiplied; base: two classes A, P(A | u) 0.1875 beside P(B | u)
  // 0.625).
  const std::string out_dup = load_error(doc(str, pairs, out + tvc("A", "5")));
  CHECK(contains(out_dup, "E-KEY-DUPLICATE") &&
        contains(out_dup, "the TargetValueCounts of the BayesOutput list class \"A\" twice"));
  CHECK(contains(load_error(doc(str, pairs, out + tvc("B", "0"))), "list class \"B\" twice"));
  // Two texts read as one class keep P6.28's guard and message (D69).
  CHECK(contains(load_error(doc(str, pairs, tvc("A", "10") + tvc("B", "12") + tvc("B ", "1"))), "E-KEY-DUPLICATE"));

  // B97: a PairCounts lists a class twice (JPMML: P(A | u) 0.12689; base the
  // last count 7: 0.5).
  const std::string pair_dup = load_error(
      doc(str, pc("u", tvc("A", "3") + tvc("A", "7") + tvc("B", "5")) + pc("v", tvc("A", "7") + tvc("B", "7")), out));
  CHECK(contains(pair_dup, "E-KEY-DUPLICATE") &&
        contains(pair_dup, "BayesInput \"s\" PairCounts \"u\" lists class \"A\" twice"));

  // P6.34 verification: a class is a value of the target, so two texts of an
  // integer target's one value ("1", "1.0") are one class twice, in the
  // BayesOutput (D80; base and the first P6.34 attempt loaded it, the engine
  // adding up the two classes' probabilities when presenting them as "1":
  // P(1 | u) 0.37539; JPMML 1.7.7 P(1 | u) 0.23077, probe
  // p6i/p6_34_naivebayes_duplicate_counts/vprobe/tgt_int_1_10.pmml) and in a
  // PairCounts (D81; the "1.0" count was never matched to class "1": P(1 | u)
  // 0.375; JPMML 0.33333, vprobe/tgt_int_pair_1_10.pmml). Distinct values of
  // the integer target load and score JPMML's P(1 | u) 0.375.
  {
    const auto int_target = [&](const std::string& pairs_in, const std::string& output) {
      std::string d = doc(str, pairs_in, output);
      const std::string from =
          R"(<DataField name="y" optype="categorical" dataType="string"><Value value="A"/><Value value="B"/></DataField>)";
      d.replace(d.find(from), from.size(),
                R"(<DataField name="y" optype="categorical" dataType="integer"><Value value="1"/><Value value="2"/></DataField>)");
      return d;
    };
    const std::string int_out = tvc("1", "10") + tvc("2", "12");
    const std::string int_pairs = pc("u", tvc("1", "3") + tvc("2", "5")) + pc("v", tvc("1", "7") + tvc("2", "7"));
    {
      const std::string path = write_document(int_target(int_pairs, int_out));
      cpmml::Model model(path, false);
      std::remove(path.c_str());
      cpmml::Input in;
      in["s"] = std::string("u");
      CHECK(std::fabs(model.evaluate(in).distribution().at("1") - 0.375) < 1e-12);
    }
    const std::string int_out_dup = load_error(int_target(int_pairs, int_out + tvc("1.0", "5")));
    CHECK(contains(int_out_dup, "E-KEY-DUPLICATE") &&
          contains(int_out_dup,
                   "the TargetValueCounts of the BayesOutput list class \"1.0\" twice (written \"1\" and \"1.0\")"));
    const std::string int_pair_dup = load_error(int_target(
        pc("u", tvc("1", "3") + tvc("1.0", "7") + tvc("2", "5")) + pc("v", tvc("1", "7") + tvc("2", "7")), int_out));
    CHECK(contains(int_pair_dup, "E-KEY-DUPLICATE") &&
          contains(int_pair_dup,
                   "BayesInput \"s\" PairCounts \"u\" lists class \"1.0\" twice (written \"1\" and \"1.0\")"));
    // A string target's "1" and "1.0" are two classes.
    CHECK(loads(doc(str, pairs, out + tvc("1", "2") + tvc("1.0", "3"))));
  }

  // B98: two PairCounts of one value (JPMML: the first one read, both in the
  // class totals: P(A | u) 0.27660; base the last one: 0.76923), the same
  // text or texts read as one value: an integer field's "1.0" beside "1"
  // (§3.4 K1: 2), a double field's "-0" beside "0", "NaN" twice.
  const std::string second_u = pc("u", tvc("A", "7") + tvc("B", "1"));
  const std::string vals_dup = load_error(doc(str, pairs + second_u, out));
  CHECK(contains(vals_dup, "E-KEY-DUPLICATE") &&
        contains(vals_dup, "BayesInput \"s\" has two PairCounts for value \"u\" (NaiveBayes.html"));
  // "u " beside "u" is kept apart by P6.6b's distinct guard
  // (lexical::without_trailing_blanks_distinct): two values, not this rule's.
  CHECK(loads(doc(str, pairs + pc("u ", tvc("A", "7")), out)));
  const auto numbers = [&](const std::string& first, const std::string& second) {
    return pc(first, tvc("A", "3") + tvc("B", "5")) + pc(second, tvc("A", "7") + tvc("B", "7"));
  };
  CHECK(contains(load_error(doc(integer, numbers("1", "1.0"), out)),
                 "two PairCounts for value \"1.0\" (written \"1\" and \"1.0\")"));
  CHECK(contains(load_error(doc(dbl, numbers("0", "-0"), out)), "two PairCounts for value \"-0\""));
  CHECK(contains(load_error(doc(dbl, numbers("NaN", "NaN"), out)), "two PairCounts for value \"NaN\""));
  // Distinct values, and one class in two PairCounts, load.
  for (const auto& [type, first, second] :
       {std::tuple{integer, "1", "2"}, std::tuple{dbl, "0", "NaN"}, std::tuple{dbl, "INF", "-INF"}}) {
    CHECK(loads(doc(type, numbers(first, second), out)));
  }
}

// Design item P6.37 (decision (12u), D83; B99, B100). -0 and 0 are one class
// of a double or float target: XML Schema 1.1 Part 2 §3.3.5 (double; §3.3.4
// float alike): "Equality is identity, except that 0 = −0 (although they are
// not identical) and NaN ≠ NaN ... 0 and −0 are thus equivalent for purposes
// of enumerations"; Second Edition §3.2.5: "there is only one NaN and only one
// zero". So the BayesOutput classes "0" and "-0" are one class twice (D80; base
// a3d9fd5 loaded two classes, written "0.0" and "-0.0", JPMML 1.7.7 loads too,
// probe p6j/p6_37_negative_zero_identity/probe/nb_dup.pmml), a PairCounts
// listing "0" and "-0.0" one class twice (D81), two TargetValueStats "0" and
// "-0" one distribution twice (D70), a float target alike; a PairCounts class
// "-0" and a TargetValueStat class "-0.0" are the BayesOutput's "0" (B99), and
// the class is written "0.0", whichever sign its text has.
static void naivebayes_negative_zero_classes() {
  const auto doc = [](const std::string& y_type, const std::string& pairs, const std::string& stats,
                      const std::string& output) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="s" optype="categorical" dataType="string"><Value value="u"/><Value value="v"/></DataField>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" optype="categorical" dataType=")" +
           y_type + R"("/>
  </DataDictionary>
  <NaiveBayesModel functionName="classification" threshold="0.001">
    <MiningSchema><MiningField name="s"/><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>
    <BayesInputs><BayesInput fieldName="s">)" +
           pairs + R"(</BayesInput><BayesInput fieldName="x"><TargetValueStats>)" + stats +
           R"(</TargetValueStats></BayesInput></BayesInputs>
    <BayesOutput fieldName="y"><TargetValueCounts>)" +
           output + R"(</TargetValueCounts></BayesOutput>
  </NaiveBayesModel>
</PMML>)";
  };
  const auto tvc = [](const std::string& cls, const std::string& count) {
    return "<TargetValueCount value=\"" + cls + "\" count=\"" + count + "\"/>";
  };
  const auto pc = [](const std::string& value, const std::string& counts) {
    return "<PairCounts value=\"" + value + "\"><TargetValueCounts>" + counts + "</TargetValueCounts></PairCounts>";
  };
  const auto tvs = [](const std::string& cls, const std::string& mean) {
    return "<TargetValueStat value=\"" + cls + "\"><GaussianDistribution mean=\"" + mean +
           "\" variance=\"1\"/></TargetValueStat>";
  };
  const auto pairs_of = [&](const std::string& zero_u, const std::string& zero_v) {
    return pc("u", tvc(zero_u, "3") + tvc("1", "5")) + pc("v", tvc(zero_v, "7") + tvc("1", "1"));
  };
  const std::string stats = tvs("0", "0") + tvs("1", "2");
  for (const std::string type : {"double", "float"}) {
    // D80: the BayesOutput lists the class 0 twice.
    const std::string out_dup =
        load_error(doc(type, pairs_of("0", "0"), stats, tvc("0", "10") + tvc("1", "12") + tvc("-0", "5")));
    CHECK(contains(out_dup, "E-KEY-DUPLICATE") &&
          contains(out_dup,
                   "the TargetValueCounts of the BayesOutput list class \"-0\" twice (written \"0\" and \"-0\")"));
    // D81: a PairCounts lists it twice.
    const std::string pair_dup = load_error(doc(type,
                                                pc("u", tvc("0", "3") + tvc("-0.0", "2") + tvc("1", "5")) +
                                                    pc("v", tvc("0", "7") + tvc("1", "1")),
                                                stats, tvc("0", "10") + tvc("1", "12")));
    CHECK(contains(pair_dup, "E-KEY-DUPLICATE") &&
          contains(pair_dup,
                   "BayesInput \"s\" PairCounts \"u\" lists class \"-0.0\" twice (written \"0\" and \"-0.0\")"));
    // D70: two TargetValueStats of the class 0.
    const std::string stat_dup = load_error(doc(type, pairs_of("0", "0"), stats + tvs("-0", "1"),
                                                tvc("0", "10") + tvc("1", "12")));
    CHECK(contains(stat_dup, "E-KEY-DUPLICATE") &&
          contains(stat_dup, "BayesInput \"x\" has two TargetValueStats for class \"-0\" (written \"0\" and \"-0\")"));
  }
  // B99: the classes of the PairCounts and TargetValueStats are the
  // BayesOutput's by value. The spelled-apart document scores as the one
  // written with "0" everywhere, which JPMML 1.7.7 scores (u, x = 0: P(0)
  // 0.6891240190079988 = 3 N(0; 0, 1) / (3 N(0; 0, 1) + 10 N(0; 2, 1)); base
  // a3d9fd5 left the "-0" count and statistics out: 0.00100 at u).
  const std::string same = doc("double", pairs_of("0", "0"), stats, tvc("0", "10") + tvc("1", "12"));
  const std::string apart =
      doc("double", pairs_of("-0", "0.0"), tvs("-0.0", "0") + tvs("1.0", "2"), tvc("-0", "10") + tvc("1", "12"));
  for (const std::string& d : {same, apart}) {
    const std::string path = write_document(d);
    cpmml::Model model(path, false);
    std::remove(path.c_str());
    cpmml::Input in;
    in["s"] = std::string("u");
    in["x"] = std::string("0");
    const auto result = model.evaluate(in);
    CHECK(result.as_string() == "0.0");
    const auto distribution = result.distribution();
    CHECK(distribution.count("-0.0") == 0 && distribution.size() == 2);
    CHECK(std::fabs(distribution.at("0.0") - 0.6891240190079988) < 1e-12);
  }
  // B100: the number of the class -0 is +0 (InternalModel::present), so a
  // double predictedValue OutputField of a TreeModel whose Node score is
  // "-0" is +0 as JPMML 1.7.7 writes it, 0.0 (probe
  // p6j/p6_37_negative_zero_identity/probe/tree_pvdouble.pmml; base a3d9fd5
  // -0.0). The fixtures compare numbers within a tolerance, which -0 passes.
  {
    const std::string path = write_document(R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" optype="categorical" dataType="double"/>
  </DataDictionary>
  <TreeModel functionName="classification">
    <MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>
    <Output><OutputField name="pvd" optype="continuous" dataType="double" feature="predictedValue"/></Output>
    <Node score="-0"><True/><ScoreDistribution value="-0" recordCount="3"/><ScoreDistribution value="1" recordCount="1"/></Node>
  </TreeModel>
</PMML>)");
    cpmml::Model model(path, false);
    std::remove(path.c_str());
    cpmml::Input in;
    in["x"] = std::string("1");
    const auto result = model.evaluate(in);
    const auto outputs = result.num_outputs();
    CHECK(result.as_string() == "0.0");
    CHECK(outputs.count("pvd") == 1 && outputs.at("pvd") == 0 && !std::signbit(outputs.at("pvd")));
  }
}

// Design item P6.37 verification (B103; decision (12u), D83). A
// GeneralRegressionModel's classes are values of the target: two PCells of one
// parameter whose targetCategory texts name one value ("0" and "-0" of a
// double target, XML Schema 1.1 Part 2 §3.3.5: "0 = −0 ... equivalent for
// purposes of enumerations"; "1" and "1.0" of an integer one) give that class
// two betas, a load error (GeneralRegression.html, ParamMatrix: a PCell "for
// each parameter and target category"; P6.28's guard, D69). JPMML 1.7.7
// refuses both documents too ("Element ParamMatrix is not valid"). The same
// text twice is the table's own business, as before: it loads.
static void grm_negative_zero_pcells() {
  const auto doc = [](const std::string& y_type, const std::string& first, const std::string& second) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" optype="categorical" dataType=")" +
           y_type + R"("><Value value="1"/><Value value="2"/></DataField>
  </DataDictionary>
  <GeneralRegressionModel modelType="multinomialLogistic" functionName="classification">
    <MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>
    <ParameterList><Parameter name="p0"/><Parameter name="p1"/></ParameterList>
    <CovariateList><Predictor name="x"/></CovariateList>
    <PPMatrix><PPCell value="1" predictorName="x" parameterName="p1"/></PPMatrix>
    <ParamMatrix>
      <PCell targetCategory=")" +
           first + R"(" parameterName="p0" beta="0.5"/>
      <PCell targetCategory=")" +
           second + R"(" parameterName="p0" beta="0.25"/>
      <PCell targetCategory=")" +
           first + R"(" parameterName="p1" beta="2"/>
    </ParamMatrix>
  </GeneralRegressionModel>
</PMML>)";
  };
  const std::string zero = load_error(doc("double", "0", "-0"));
  CHECK(contains(zero, "E-KEY-DUPLICATE") &&
        contains(zero, "PCell targetCategory \"-0\" and \"0\" of parameter \"p0\" are one class of the target"));
  const std::string one = load_error(doc("integer", "1", "1.0"));
  CHECK(contains(one, "E-KEY-DUPLICATE") &&
        contains(one, "PCell targetCategory \"1.0\" and \"1\" of parameter \"p0\" are one class of the target"));
  // P6.39 (B106, D84): the same text twice is one class twice too (base
  // f0f3181 loaded it, keeping the last beta).
  const std::string same = load_error(doc("double", "0", "0"));
  CHECK(contains(same, "E-KEY-DUPLICATE") && contains(same, "PCells of parameter \"p0\" name class \"0\" twice"));
  // B103: targetReferenceCategory "-0" names the PCells' "0", one class (the
  // reference, η = 0), so the document scores as the one written "0" for
  // both: two classes, 0.0 and 1.0 (base a3d9fd5: three, the reference -0.0
  // beside the PCells' 0.0).
  const auto ref_doc = [](const std::string& reference) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" optype="categorical" dataType="double"/>
  </DataDictionary>
  <GeneralRegressionModel modelType="multinomialLogistic" functionName="classification" targetReferenceCategory=")" +
           reference + R"(">
    <MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>
    <ParameterList><Parameter name="p0"/><Parameter name="p1"/></ParameterList>
    <CovariateList><Predictor name="x"/></CovariateList>
    <PPMatrix><PPCell value="1" predictorName="x" parameterName="p1"/></PPMatrix>
    <ParamMatrix>
      <PCell targetCategory="0" parameterName="p0" beta="0.5"/>
      <PCell targetCategory="1" parameterName="p0" beta="-0.5"/>
      <PCell targetCategory="1" parameterName="p1" beta="2"/>
    </ParamMatrix>
  </GeneralRegressionModel>
</PMML>)";
  };
  std::map<std::string, double> written_once;
  for (const std::string reference : {"0", "-0"}) {
    const std::string ref_path = write_document(ref_doc(reference));
    cpmml::Model ref_model(ref_path, false);
    std::remove(ref_path.c_str());
    cpmml::Input in;
    in["x"] = std::string("1");
    const auto distribution = ref_model.evaluate(in).distribution();
    CHECK(distribution.size() == 2 && distribution.count("0.0") == 1 && distribution.count("1.0") == 1);
    if (reference == "0") {
      written_once.insert(distribution.begin(), distribution.end());
    } else {
      for (const auto& [cls, p] : written_once)
        CHECK(distribution.count(cls) == 1 && std::fabs(distribution.at(cls) - p) < 1e-15);
    }
  }
}

// Design item P6.28, verification (decision (10n); D69, B84). A categorical
// string target's class texts are read without their trailing blanks
// (DataDictionary.html: "Trailing blanks in categorical input values are not
// significant, and categorical values in PMML must not have trailing
// blanks"). Two texts of one table of classes written differently that read
// as one class (no target Value keeping them apart) are a load error, as the
// distinct guard of the decision asks (E-KEY-DUPLICATE; Transformations.html:
// "it is an error if the table entries used for matching are not unique"),
// never a silent merge in which the later entry overwrites the earlier; and a
// class text made only of blanks, which would read as the empty string that
// the readers take for an absent attribute, is a load error
// (E-VALUE-MALFORMED). A Node score "a" beside a ScoreDistribution "a ", and
// PCells "a" and "a " of different parameters, are not tables with two
// entries, and load; the same text written twice in one table is P6.39's
// load error (one_entry_per_class).
static void target_category_blanks() {
  const auto doc = [](const std::string& values, const std::string& model) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" optype="categorical" dataType="string">)" +
           values + R"(</DataField>
  </DataDictionary>)" +
           model + "</PMML>";
  };
  const std::string mining = R"(<MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>)";
  const auto regression = [&](const std::string& c1, const std::string& c2, const std::string& output = "") {
    return R"(<RegressionModel functionName="classification" normalizationMethod="softmax">)" + mining + output +
           R"(<RegressionTable intercept="0" targetCategory=")" + c1 +
           R"("><NumericPredictor name="x" coefficient="1"/></RegressionTable>
      <RegressionTable intercept="0" targetCategory=")" +
           c2 + R"("><NumericPredictor name="x" coefficient="-1"/></RegressionTable>
      <RegressionTable intercept="0" targetCategory="b"/></RegressionModel>)";
  };
  const auto has = [](const std::string& error, const char* code) { return error.find(code) != std::string::npos; };

  // RegressionTables (the verification probe p6.pmml: base merged a and "a "
  // into one class whose probabilities summed to 0.335).
  CHECK(has(load_error(doc("", regression("a", "a "))), "E-KEY-DUPLICATE"));
  CHECK(has(load_error(doc(R"(<Value value="a"/><Value value="b"/>)", regression("a", "a "))), "E-KEY-DUPLICATE"));
  CHECK(loads(doc(R"(<Value value="a"/><Value value="a "/><Value value="b"/>)", regression("a", "a "))));
  CHECK(loads(doc("", regression("a ", "c "))));
  // The same text twice is not this rule's but P6.39's (one entry per class,
  // D84; test one_entry_per_class).
  CHECK(contains(load_error(doc("", regression("a", "a"))), "RegressionTables 1 and 2 name class \"a\" twice"));

  // A class text of blanks only (the probe p4.pmml: an OutputField
  // probability value=" " read as the predicted class's probability).
  CHECK(has(load_error(doc("", regression(" ", "c"))), "E-VALUE-MALFORMED"));
  const auto out = [](const std::string& feature, const std::string& value) {
    return R"(<Output><OutputField name="o" optype="continuous" dataType="double" feature=")" + feature +
           R"(" value=")" + value + R"("/></Output>)";
  };
  CHECK(has(load_error(doc("", regression("a", "c", out("probability", " ")))), "E-VALUE-MALFORMED"));
  CHECK(has(load_error(doc("", regression("a", "c", out("residual", "\t")))), "E-VALUE-MALFORMED"));
  CHECK(loads(doc("", regression("a", "c", out("probability", "a ")))));
  // A Value of blanks only that names the class: read as the empty string.
  CHECK(has(load_error(doc(R"(<Value value=" "/><Value value="b"/>)", regression(" ", "c"))), "E-VALUE-MALFORMED"));
  // A numeric target is not read so.
  {
    std::string numeric = doc("", R"(<TreeModel functionName="regression">)" + mining +
                                      R"(<Node score="1 "><True/></Node></TreeModel>)");
    numeric.replace(numeric.find(R"(optype="categorical" dataType="string")"), 38,
                    R"(optype="continuous" dataType="double")");
    CHECK(loads(numeric));
  }

  // TreeModel.
  const auto tree = [&](const std::string& score, const std::string& d1, const std::string& d2) {
    return R"(<TreeModel functionName="classification">)" + mining + R"(<Node score="b"><True/><Node score=")" +
           score + R"("><SimplePredicate field="x" operator="lessThan" value="0"/><ScoreDistribution value=")" + d1 +
           R"(" recordCount="3"/><ScoreDistribution value=")" + d2 +
           R"(" recordCount="1"/></Node><Node score="b"><True/></Node></Node></TreeModel>)";
  };
  // The probe p5.pmml: Node score=" " read as a Node without a score.
  CHECK(has(load_error(doc("", tree(" ", "a", "b"))), "E-VALUE-MALFORMED"));
  CHECK(has(load_error(doc("", tree("a", " ", "b"))), "E-VALUE-MALFORMED"));
  CHECK(has(load_error(doc("", tree("a", "a", "a "))), "E-KEY-DUPLICATE"));
  CHECK(loads(doc("", tree("a", "a ", "b"))));
  CHECK(loads(doc("", tree("a ", "a", "b\t"))));

  // NaiveBayes: the BayesOutput's, a PairCounts' and a TargetValueStats'
  // classes.
  const auto bayes = [&](const std::string& out1, const std::string& pair1, const std::string& stat1) {
    std::string d = doc("", R"(<NaiveBayesModel functionName="classification" threshold="0.001">
      <MiningSchema><MiningField name="c"/><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>
      <BayesInputs>
        <BayesInput fieldName="c"><PairCounts value="p"><TargetValueCounts><TargetValueCount value=")" +
                            pair1 + R"(" count="6"/><TargetValueCount value="b" count="1"/></TargetValueCounts></PairCounts></BayesInput>
        <BayesInput fieldName="x"><TargetValueStats><TargetValueStat value=")" +
                            stat1 + R"("><GaussianDistribution mean="0" variance="1"/></TargetValueStat><TargetValueStat value="b"><GaussianDistribution mean="2" variance="1"/></TargetValueStat></TargetValueStats></BayesInput>
      </BayesInputs>
      <BayesOutput fieldName="y"><TargetValueCounts><TargetValueCount value=")" +
                            out1 + R"(" count="8"/><TargetValueCount value="b" count="8"/></TargetValueCounts></BayesOutput>
    </NaiveBayesModel>)");
    d.replace(d.find("<DataField name=\"x\""), 0, R"(<DataField name="c" optype="categorical" dataType="string"/>)");
    return d;
  };
  CHECK(loads(bayes("a ", "a ", "a ")));
  CHECK(has(load_error(bayes("b ", "a", "a")), "E-KEY-DUPLICATE"));
  CHECK(has(load_error(bayes("a", "b ", "a")), "E-KEY-DUPLICATE"));
  CHECK(has(load_error(bayes("a", "a", "b ")), "E-KEY-DUPLICATE"));
  CHECK(has(load_error(bayes(" ", "a", "a")), "E-VALUE-MALFORMED"));

  // SupportVectorMachine: a machine's two classes.
  const auto svm = [&](const std::string& target, const std::string& alternate) {
    return doc("", R"(<SupportVectorMachineModel functionName="classification" classificationMethod="OneAgainstOne">)" +
                       mining + R"(<LinearKernelType/>
      <VectorDictionary numberOfVectors="1"><VectorFields numberOfFields="1"><FieldRef field="x"/></VectorFields>
        <VectorInstance id="1"><Array type="real" n="1">1</Array></VectorInstance></VectorDictionary>
      <SupportVectorMachine targetCategory=")" +
                       target + R"(" alternateTargetCategory=")" + alternate + R"(">
        <SupportVectors numberOfSupportVectors="1"><SupportVector vectorId="1"/></SupportVectors>
        <Coefficients numberOfCoefficients="1" absoluteValue="0.25"><Coefficient value="1"/></Coefficients>
      </SupportVectorMachine></SupportVectorMachineModel>)");
  };
  CHECK(loads(svm("a ", "b ")));
  CHECK(has(load_error(svm("a", "a ")), "E-KEY-DUPLICATE"));
  CHECK(has(load_error(svm("a", " ")), "E-VALUE-MALFORMED"));

  // NeuralNetwork: the NeuralOutputs' classes.
  const auto network = [&](const std::string& c1, const std::string& c2) {
    return doc("", R"(<NeuralNetwork functionName="classification" activationFunction="identity">)" + mining +
                       R"(<NeuralInputs><NeuralInput id="0"><DerivedField optype="continuous" dataType="double"><FieldRef field="x"/></DerivedField></NeuralInput></NeuralInputs>
      <NeuralLayer normalizationMethod="softmax"><Neuron id="1" bias="0"><Con from="0" weight="1"/></Neuron><Neuron id="2" bias="0"><Con from="0" weight="-1"/></Neuron></NeuralLayer>
      <NeuralOutputs>
        <NeuralOutput outputNeuron="1"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="y" value=")" +
                       c1 + R"("/></DerivedField></NeuralOutput>
        <NeuralOutput outputNeuron="2"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="y" value=")" +
                       c2 + R"("/></DerivedField></NeuralOutput>
      </NeuralOutputs></NeuralNetwork>)");
  };
  CHECK(loads(network("a ", "b ")));
  CHECK(has(load_error(network("a", "a ")), "E-KEY-DUPLICATE"));

  // GeneralRegression: the PCells of one parameter; the same class under two
  // parameters is no table with two entries.
  const auto grm = [&](const std::string& c1, const std::string& c2, const std::string& param2) {
    return doc("", R"(<GeneralRegressionModel functionName="classification" modelType="multinomialLogistic" targetReferenceCategory="c">)" +
                       mining + R"(<ParameterList><Parameter name="p0"/><Parameter name="p1"/></ParameterList>
      <CovariateList><Predictor name="x"/></CovariateList>
      <PPMatrix><PPCell value="1" predictorName="x" parameterName="p1"/></PPMatrix>
      <ParamMatrix>
        <PCell targetCategory=")" +
                       c1 + R"(" parameterName="p0" beta="0.5"/>
        <PCell targetCategory=")" +
                       c2 + R"(" parameterName=")" + param2 + R"(" beta="1.0"/>
        <PCell targetCategory="b" parameterName="p0" beta="0.2"/>
      </ParamMatrix></GeneralRegressionModel>)");
  };
  CHECK(loads(grm("a", "a ", "p1")));
  CHECK(has(load_error(grm("a", "a ", "p0")), "E-KEY-DUPLICATE"));
  CHECK(has(load_error(grm(" ", "a", "p1")), "E-VALUE-MALFORMED"));

  // Targets: the TargetValues of a Target.
  const auto targets = [&](const std::string& v1, const std::string& v2) {
    std::string d = doc("", regression("a", "c"));
    d.replace(d.find("<RegressionTable"), 0,
              R"(<Targets><Target field="y"><TargetValue value=")" + v1 + R"(" priorProbability="0.5"/><TargetValue value=")" +
                  v2 + R"(" priorProbability="0.5"/></Target></Targets>)");
    return d;
  };
  CHECK(loads(targets("a ", "b ")));
  CHECK(has(load_error(targets("a", "a ")), "E-KEY-DUPLICATE"));
  CHECK(has(load_error(targets("a", " ")), "E-VALUE-MALFORMED"));
}

// Design item P6.32 (B87): a segment MiningField of an enclosing DerivedField is
// typed by that DerivedField (the fixtures' tolerance cannot see a float bound).
static void segment_scope_fields() {
  const auto doc = [](const std::string& type, const std::string& attrs) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <MiningModel functionName="regression">
    <MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>
    <LocalTransformations>
      <DerivedField name="z" optype="continuous" dataType=")" +
           type + R"("><FieldRef field="x"/></DerivedField>
      <DerivedField name="s" optype="categorical" dataType="string"><Constant dataType="string">5</Constant></DerivedField>
    </LocalTransformations>
    <Segmentation multipleModelMethod="sum">
      <Segment><True/>
        <RegressionModel functionName="regression">
          <MiningSchema><MiningField name="z" )" +
           attrs + R"(/></MiningSchema>
          <RegressionTable intercept="0"><NumericPredictor name="z" coefficient="1"/></RegressionTable>
        </RegressionModel>
      </Segment>
    </Segmentation>
  </MiningModel></PMML>)";
  };
  const auto score = [](const cpmml::Model& model, const std::string& x) {
    cpmml::Input input;
    if (x != "N/A") input["x"] = x;
    return model.evaluate(input);
  };
  const std::string clamp = R"(outliers="asExtremeValues" lowValue="0.1" highValue="3")";
  // A float field's bound is the float nearest it (P6.2; JPMML 1.7.7
  // 0.10000000149011612); a double field's the double.
  CHECK(score(load(doc("float", clamp)), "0").as_double() == static_cast<double>(0.1f));
  CHECK(score(load(doc("double", clamp)), "0").as_double() == 0.1);
  CHECK(score(load(doc("double", clamp)), "7").as_double() == 3);
  CHECK(score(load(doc("double", clamp)), "2").as_double() == 2);
  // An integer field keeps a fractional bound as the double (D22).
  CHECK(score(load(doc("integer", R"(outliers="asExtremeValues" lowValue="1.5" highValue="3")")), "0").as_double() ==
        1.5);
  // asMissingValues, and missingValueReplacement read in the field's type.
  const std::string as_missing =
      R"(outliers="asMissingValues" lowValue="1" highValue="3" missingValueReplacement="2.5")";
  CHECK(score(load(doc("double", as_missing)), "7").as_double() == 2.5);
  CHECK(score(load(doc("double", as_missing)), "N/A").as_double() == 2.5);
  CHECK(score(load(doc("double", as_missing)), "2").as_double() == 2);
  // Decided 2026-11-22 (11q): a malformed attribute on such a MiningField is a
  // load error, as on a MiningField of a DataField; an alias's included.
  CHECK(load_error(doc("double", clamp)).empty());
  CHECK(!load_error(doc("double", R"(outliers="asExtremeValues" lowValue="abc")")).empty());
  CHECK(!load_error(doc("double", R"(missingValueReplacement="abc")")).empty());
  CHECK(!load_error(doc("double", R"(invalidValueTreatment="asValue")")).empty());
  CHECK(!load_error(doc("double", R"(invalidValueTreatment="bogus")")).empty());
  CHECK(!load_error(doc("double", R"(importance="abc")")).empty());
  CHECK(!load_error(doc("double", R"(optype="bogus")")).empty());
  // A MiningField without treatments is an alias: the value as it is.
  CHECK(score(load(doc("double", "")), "7").as_double() == 7);
  CHECK(score(load(doc("double", "")), "N/A").empty());
  // A string DerivedField has no outliers (MiningSchema.html: "Outliers are
  // valid numeric values"; P6.26, B81): s keeps its value.
  {
    std::string text = doc("double", "");
    text.replace(
        text.find(R"(<MiningField name="z" />)"), 24,
        R"(<MiningField name="z"/><MiningField name="s" outliers="asExtremeValues" lowValue="10" highValue="30"/>)");
    text.replace(
        text.find(R"(<NumericPredictor name="z" coefficient="1"/>)"), 44,
        R"(<NumericPredictor name="z" coefficient="1"/><CategoricalPredictor name="s" value="5" coefficient="100"/>)");
    CHECK(score(load(text), "1").as_double() == 101);
  }
  // A segment that reads an input again without its trailing blanks (P6.6b)
  // and treats a parent DerivedField runs both: c "a " is "a" (DataDictionary
  // .html: "Trailing blanks in categorical input values are not significant"),
  // and z = 7 is clamped to 3.
  {
    const cpmml::Model model = load(R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="c" optype="ordinal" dataType="string"/>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <MiningModel functionName="regression">
    <MiningSchema><MiningField name="x"/><MiningField name="c"/><MiningField name="y" usageType="target"/></MiningSchema>
    <LocalTransformations>
      <DerivedField name="z" optype="continuous" dataType="double"><FieldRef field="x"/></DerivedField>
    </LocalTransformations>
    <Segmentation multipleModelMethod="sum">
      <Segment><True/>
        <RegressionModel functionName="regression">
          <MiningSchema><MiningField name="c" optype="categorical"/>
            <MiningField name="z" outliers="asExtremeValues" lowValue="1" highValue="3"/></MiningSchema>
          <RegressionTable intercept="0"><NumericPredictor name="z" coefficient="1"/>
            <CategoricalPredictor name="c" value="a" coefficient="100"/></RegressionTable>
        </RegressionModel>
      </Segment>
    </Segmentation>
  </MiningModel></PMML>)");
    cpmml::Input input;
    input["x"] = "7";
    input["c"] = "a ";
    CHECK(model.evaluate(input).as_double() == 103);
  }
}

// Design item P6.33 (B80, B88, B89, D65, D74, D75; choice (b) of P6.24): a
// NearestNeighborModel whose KNNInputs are DataFields reads each training
// cell through the KNNInput's MiningField, and every model its target cells
// through the target's (MiningSchema.html: "All data entering a model must
// pass through the MiningSchema"). A training value with no value is no
// number: a record that needs it has no prediction (D75). A cell invalid
// under returnInvalid, by default or written, makes every record an invalid
// result, evaluate and validate alike, and the document loads; a MiningModel
// answers validate as its evaluation does: false for a record that reaches
// such a segment, true for one that does not (JPMML 1.7.7: selectFirst
// scores a record that selects another segment, fails one that selects the
// KNN segment).
static void knn_direct_training_cells() {
  const auto knn = [](const std::string& field, const std::string& attrs, const std::string& cell) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double">)" + field + R"(</DataField>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <NearestNeighborModel functionName="regression" numberOfNeighbors="1" continuousScoringMethod="average">
    <MiningSchema><MiningField name="x")" + attrs + R"(/><MiningField name="y" usageType="target"/></MiningSchema>
    <TrainingInstances>
      <InstanceFields><InstanceField field="x" column="x"/><InstanceField field="y" column="y"/></InstanceFields>
      <InlineTable>
        <row><x>1</x><y>1</y></row><row>)" + cell + R"(<y>2</y></row><row><x>5</x><y>3</y></row>
      </InlineTable>
    </TrainingInstances>
    <ComparisonMeasure kind="distance"><euclidean/></ComparisonMeasure>
    <KNNInputs><KNNInput field="x"/></KNNInputs>
  </NearestNeighborModel>
</PMML>)";
  };
  const std::string interval = R"(<Interval closure="closedClosed" leftMargin="0" rightMargin="10"/>)";
  const cpmml::Input eight{{"x", "8"}};
  for (const std::string& attrs : {std::string(), std::string(R"( invalidValueTreatment="returnInvalid")")}) {
    CHECK(load_error(knn(interval, attrs, "<x>20</x>")).empty());
    cpmml::Model model = load(knn(interval, attrs, "<x>20</x>"));
    CHECK(throws<cpmml::InvalidValueException>([&] { model.evaluate(eight); }));
    CHECK(!model.validate(eight));
  }
  {
    cpmml::Model model = load(knn(interval, R"( invalidValueTreatment="asValue" invalidValueReplacement="9")", "<x>20</x>"));
    CHECK(model.evaluate(eight).as_double() == 2.0);
    CHECK(model.validate(eight));
  }
  {
    // asIs keeps the cell 20, so 5 is the nearest to 8.
    cpmml::Model model = load(knn(interval, R"( invalidValueTreatment="asIs")", "<x>20</x>"));
    CHECK(model.evaluate(eight).as_double() == 3.0);
    CHECK(model.validate(eight));
  }
  // An absent and an empty cell are missing (D54) and take the replacement.
  for (const std::string& cell : {std::string(), std::string("<x></x>")}) {
    cpmml::Model model = load(knn("", R"( missingValueReplacement="9")", cell));
    CHECK(model.evaluate(eight).as_double() == 2.0);
  }
  // A malformed cell is a load error under returnInvalid and asIs, as it was
  // (MiningField::handle_malformed), and takes asValue's replacement.
  CHECK(load_error(knn("", "", "<x>abc</x>")) == "\"abc\" is not a valid double");
  CHECK(load_error(knn("", R"( invalidValueTreatment="asIs")", "<x>abc</x>")) == "\"abc\" is not a valid double");
  CHECK(load(knn("", R"( invalidValueTreatment="asValue" invalidValueReplacement="9")", "<x>abc</x>"))
            .evaluate(eight)
            .as_double() == 2.0);
  // An integer cell is document text (§3.4 K1), as before: "9.0" is 9.
  {
    std::string doc = knn("", "", "<x>9.0</x>");
    doc.replace(doc.find(R"(dataType="double">)"), 18, R"(dataType="integer">)");
    CHECK(load(doc).evaluate(eight).as_double() == 2.0);
  }
  // A cell with no value after its MiningField (a marker under asIs, an
  // empty cell, both without a replacement) is no number (D75, B88): every
  // record with the input has no prediction, and validates (a missing value
  // is not an invalid one).
  for (const std::string& cell : {std::string("<x>NA</x>"), std::string("<x></x>")}) {
    cpmml::Model model = load(knn(R"(<Value value="NA" property="missing"/>)", R"( invalidValueTreatment="asIs")", cell));
    CHECK(model.evaluate(eight).empty());
    CHECK(model.evaluate(cpmml::Input{{"x", "0"}}).empty());
    CHECK(model.validate(eight));
  }

  // The target's cells (B89).
  const auto knn_y = [](const std::string& field, const std::string& attrs, const std::string& cell,
                        const std::string& function = "regression") {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" )" + field + R"(</DataField>
  </DataDictionary>
  <NearestNeighborModel functionName=")" + function + R"(" numberOfNeighbors="1">
    <MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target")" + attrs + R"(/></MiningSchema>
    <TrainingInstances>
      <InstanceFields><InstanceField field="x" column="x"/><InstanceField field="y" column="y"/></InstanceFields>
      <InlineTable>
        <row><x>1</x><y>1</y></row><row><x>2</x>)" + cell + R"(</row><row><x>5</x><y>3</y></row>
      </InlineTable>
    </TrainingInstances>
    <ComparisonMeasure kind="distance"><euclidean/></ComparisonMeasure>
    <KNNInputs><KNNInput field="x"/></KNNInputs>
  </NearestNeighborModel>
</PMML>)";
  };
  const std::string dbl = R"(optype="continuous" dataType="double">)";
  const std::string dbl_iv = dbl + interval;
  const cpmml::Input two{{"x", "2"}};
  const cpmml::Input zero{{"x", "0"}};
  for (const std::string& attrs : {std::string(), std::string(R"( invalidValueTreatment="returnInvalid")")}) {
    // Invalid (outside the Interval) or malformed: every record invalid, the
    // document loads (D74).
    for (const std::string& doc : {knn_y(dbl_iv, attrs, "<y>20</y>"), knn_y(dbl, attrs, "<y>abc</y>")}) {
      CHECK(load_error(doc).empty());
      cpmml::Model model = load(doc);
      CHECK(throws<cpmml::InvalidValueException>([&] { model.evaluate(zero); }));
      CHECK(!model.validate(zero));
    }
  }
  CHECK(load(knn_y(dbl_iv, R"( invalidValueTreatment="asIs")", "<y>20</y>")).evaluate(two).as_double() == 20.0);
  CHECK(load(knn_y(dbl_iv, R"( invalidValueTreatment="asValue" invalidValueReplacement="9")", "<y>20</y>"))
            .evaluate(two)
            .as_double() == 9.0);
  CHECK(load(knn_y(dbl, R"( invalidValueTreatment="asValue" invalidValueReplacement="9")", "<y>abc</y>"))
            .evaluate(two)
            .as_double() == 9.0);
  CHECK(load(knn_y(dbl, R"( outliers="asExtremeValues" highValue="4")", "<y>20</y>")).evaluate(two).as_double() ==
        4.0);
  // Missing: absent, empty, a marker by text or by value, replaced or not.
  const std::string marker = dbl + R"(<Value value="-999" property="missing"/><Value value="NA" property="missing"/>)";
  for (const std::string& cell : {std::string(), std::string("<y></y>"), std::string("<y>NA</y>"),
                                  std::string("<y>-999.0</y>")}) {
    CHECK(load(knn_y(marker, R"( missingValueReplacement="7")", cell)).evaluate(two).as_double() == 7.0);
    cpmml::Model model = load(knn_y(marker, "", cell));
    CHECK(model.evaluate(two).empty());              // the neighbour has no target value (D75)
    CHECK(model.evaluate(zero).as_double() == 1.0);  // another neighbour
  }
  // Classification: a class outside the target's Values.
  {
    const std::string cls = R"(optype="categorical" dataType="string"><Value value="1"/><Value value="3"/>)";
    cpmml::Model invalid = load(knn_y(cls, "", "<y>2</y>", "classification"));
    CHECK(throws<cpmml::InvalidValueException>([&] { invalid.evaluate(zero); }));
    CHECK(load(knn_y(cls, R"( invalidValueTreatment="asValue" invalidValueReplacement="3")", "<y>2</y>",
                     "classification"))
              .evaluate(two)
              .as_string() == "3");
    CHECK(load(knn_y(cls, R"( invalidValueTreatment="asIs")", "<y>2</y>", "classification")).evaluate(two).as_string() ==
          "2");
    // A missing class is no class: the neighbour gives no prediction.
    cpmml::Model missing = load(knn_y(cls, "", "<y></y>", "classification"));
    CHECK(missing.evaluate(two).empty());
    CHECK(missing.evaluate(zero).as_string() == "1");
  }

  const auto mining = [](const std::string& method, const std::string& predicate) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double">
      <Interval closure="closedClosed" leftMargin="0" rightMargin="10"/>
    </DataField>
    <DataField name="w" optype="continuous" dataType="double"/>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <MiningModel functionName="regression">
    <MiningSchema><MiningField name="x"/><MiningField name="w"/><MiningField name="y" usageType="target"/></MiningSchema>
    <Segmentation multipleModelMethod=")" + method + R"(">
      <Segment id="1">)" + predicate + R"(
        <NearestNeighborModel functionName="regression" numberOfNeighbors="1" continuousScoringMethod="average">
          <MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>
          <TrainingInstances>
            <InstanceFields><InstanceField field="x" column="x"/><InstanceField field="y" column="y"/></InstanceFields>
            <InlineTable><row><x>1</x><y>1</y></row><row><x>20</x><y>2</y></row></InlineTable>
          </TrainingInstances>
          <ComparisonMeasure kind="distance"><euclidean/></ComparisonMeasure>
          <KNNInputs><KNNInput field="x"/></KNNInputs>
        </NearestNeighborModel>
      </Segment>
      <Segment id="2"><True/>
        <RegressionModel functionName="regression">
          <MiningSchema><MiningField name="w"/><MiningField name="y" usageType="target"/></MiningSchema>
          <RegressionTable intercept="3"><NumericPredictor name="w" coefficient="1"/></RegressionTable>
        </RegressionModel>
      </Segment>
    </Segmentation>
  </MiningModel>
</PMML>)";
  };
  const cpmml::Input other{{"x", "1"}, {"w", "1"}};
  const cpmml::Input reaches{{"x", "1"}, {"w", "-1"}};
  const cpmml::Input refused{{"x", "11"}, {"w", "1"}};
  {
    cpmml::Model model = load(mining("selectFirst", R"(<SimplePredicate field="w" operator="lessThan" value="0"/>)"));
    CHECK(model.evaluate(other).as_double() == 4.0);
    CHECK(model.validate(other));
    CHECK(throws<cpmml::InvalidValueException>([&] { model.evaluate(reaches); }));
    CHECK(!model.validate(reaches));
    CHECK(!model.validate(refused));  // the MiningModel's own input, as before
  }
  {
    cpmml::Model model = load(mining("average", "<True/>"));
    CHECK(throws<cpmml::InvalidValueException>([&] { model.evaluate(other); }));
    CHECK(!model.validate(other));
  }
  {
    // Nested: the MiningModel is itself a segment of a MiningModel.
    std::string doc = mining("average", "<True/>");
    const std::string open = R"(<MiningModel functionName="regression">)";
    const size_t at = doc.find(open);
    const size_t end = doc.find("</MiningModel>");
    const std::string inner = doc.substr(at, end + 14 - at);
    const std::string outer = open +
                              R"(<MiningSchema><MiningField name="x"/><MiningField name="w"/><MiningField name="y" usageType="target"/></MiningSchema>)"
                              R"(<Segmentation multipleModelMethod="selectFirst"><Segment id="o"><True/>)" +
                              inner + "</Segment></Segmentation></MiningModel>";
    doc.replace(at, end + 14 - at, outer);
    cpmml::Model model = load(doc);
    CHECK(throws<cpmml::InvalidValueException>([&] { model.evaluate(other); }));
    CHECK(!model.validate(other));
  }
}

// Design item P6.71 (B90): a NearestNeighborModel whose KNNInputs are
// DerivedFields (the derived path) reads its training cells as the direct
// path does, by one reader (knnmodel.h training_cell): a cell is the
// document's data, not an input (D54), read as document text (Value::document,
// §3.4 K1, D22), through its MiningField (MiningSchema.html: "All data
// entering a model must pass through the MiningSchema"; KNN.html,
// InstanceField: "If a DerivedField is used and isTransformed is false, the
// training instances will also need to be transformed together with the k-NN
// input"). Each case is one cell of the second of the training instances
// (1, 1), (cell, 2), (5, 3) of a field x of the given type (booleans: (false,
// 1), (cell, 2); strings: (a, 1), (cell, 2), (c, 3) under delta), k = 1, in
// the direct document (KNNInput x) and the derived one (KNNInput dx =
// FieldRef x): the two give the same outcome for every query, and that
// outcome is the expected one, JPMML 1.7.7's unless the case names a D-rule
// (probes p6zg/p6_71_knn_derived_cells/probe). The base read the derived
// path's cells by the strict input reader (D42): an integer's "2.0" was a load
// error there (Invalid value for field x: "2.0" is not a valid integer), and
// an explicit returnInvalid was a load error where the direct path makes
// every record an invalid result (D74).
static void knn_derived_training_cells() {
  const auto knn = [](bool derived, const std::string& type, const std::string& optype, const std::string& values,
                      const std::string& attrs, const std::string& cell) {
    const std::string x = cell == "ABSENT" ? std::string() : "<x>" + cell + "</x>";
    std::string rows = "<row><x>1</x><y>1</y></row><row>" + x + "<y>2</y></row><row><x>5</x><y>3</y></row>";
    if (type == "boolean") rows = "<row><x>false</x><y>1</y></row><row>" + x + "<y>2</y></row>";
    if (type == "string")
      rows = "<row><x>a</x><y>1</y></row><row>" + x + "<y>2</y></row><row><x>c</x><y>3</y></row>";
    const std::string compare = type == "string" ? R"( compareFunction="delta")" : "";
    const std::string lt = derived ? R"(<LocalTransformations><DerivedField name="dx" optype=")" + optype +
                                         R"(" dataType=")" + type + R"("><FieldRef field="x"/></DerivedField></LocalTransformations>)"
                                   : std::string();
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="x" optype=")" + optype + R"(" dataType=")" + type + R"(">)" + values + R"(</DataField>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <NearestNeighborModel functionName="regression" numberOfNeighbors="1" continuousScoringMethod="average">
    <MiningSchema><MiningField name="x")" + attrs + R"(/><MiningField name="y" usageType="target"/></MiningSchema>)" + lt + R"(
    <TrainingInstances>
      <InstanceFields><InstanceField field="x" column="x"/><InstanceField field="y" column="y"/></InstanceFields>
      <InlineTable>)" + rows + R"(</InlineTable>
    </TrainingInstances>
    <ComparisonMeasure kind="distance"><euclidean/></ComparisonMeasure>
    <KNNInputs><KNNInput field=")" + (derived ? "dx" : "x") + R"(")" + compare + R"(/></KNNInputs>
  </NearestNeighborModel>
</PMML>)";
  };
  // The outcome of a document over `queries`: "LOAD <message>" when it does
  // not load, else each query's prediction, "INVALID" or "N/A", joined by
  // blanks.
  const auto outcome = [](const std::string& doc, const std::vector<std::string>& queries) {
    const std::string error = load_error(doc);
    if (!error.empty()) return "LOAD " + error;
    cpmml::Model model = load(doc);
    std::string out;
    for (const std::string& q : queries) {
      if (!out.empty()) out += ' ';
      try {
        const cpmml::Result result = model.evaluate(cpmml::Input{{"x", q}});
        out += result.empty() ? std::string("N/A") : result.as_string();
      } catch (const cpmml::InvalidValueException&) {
        out += "INVALID";
      }
    }
    return out;
  };
  struct Case {
    std::string type, optype, values, attrs, cell, expected;
  };
  const std::string iv = R"(<Interval closure="closedClosed" leftMargin="0" rightMargin="10"/>)";
  const std::string na = R"(<Value value="NA" property="missing"/>)";
  const std::string abc = R"(<Value value="a"/><Value value="b"/><Value value="c"/>)";
  const std::string scored = "1.0 2.0 3.0 3.0", replaced = "1.0 1.0 3.0 2.0", invalid = "INVALID INVALID INVALID INVALID";
  const std::vector<Case> cases = {
      // An integer's document text is an xs:integer or an xs:double literal
      // (K1, D22): 2.0, 2e0, " 2 " (whiteSpace collapse), +2 are the integer 2.
      {"integer", "continuous", "", "", "2.0", scored},
      {"integer", "continuous", "", "", "2e0", scored},
      {"integer", "continuous", "", "", " 2 ", scored},
      {"integer", "continuous", "", "", "+2", scored},
      {"integer", "continuous", iv, "", "2.0", scored},
      // 2.5 is read as the double 2.5 (D22; JPMML refuses it: ValueCheckException).
      {"integer", "continuous", "", "", "2.5", scored},
      // 20.0 is invalid and takes asValue 9; -1.0 is the marker -1 by value
      // (P6.4) and takes the replacement 8; 2.0x is no number, asValue 9.
      {"integer", "continuous", iv, R"( invalidValueTreatment="asValue" invalidValueReplacement="9")", "20.0", replaced},
      {"integer", "continuous", R"(<Value value="-1" property="missing"/>)", R"( missingValueReplacement="8")", "-1.0",
       replaced},
      {"integer", "continuous", "", R"( invalidValueTreatment="asValue" invalidValueReplacement="9")", "2.0x", replaced},
      // A double literal under asMissing or asValue is read, not replaced
      // (a document that loaded on base, which replaced it on the derived
      // path only): 2.0 is 2 (JPMML alike), 2.5 the double 2.5 (D22; JPMML
      // finds it invalid and replaces it, 1.0 1.0 3.0 2.0). Beside an
      // Interval [0, 1], 2.0 is outside it: asIs keeps it, an explicit
      // returnInvalid makes every record invalid; outliers asMissingValues
      // [0, 1.5] make it missing, 9; " 2E0 " is 2.
      {"integer", "continuous", "", R"( invalidValueTreatment="asMissing" missingValueReplacement="9")", "2.0", scored},
      {"integer", "continuous", "", R"( invalidValueTreatment="asValue" invalidValueReplacement="7")", "2.0", scored},
      {"integer", "continuous", "", R"( invalidValueTreatment="asMissing" missingValueReplacement="9")", "2.5", scored},
      {"integer", "continuous", "", R"( invalidValueTreatment="asValue" invalidValueReplacement="7")", "2.5", scored},
      {"integer", "continuous", R"(<Interval closure="closedClosed" leftMargin="0" rightMargin="1"/>)",
       R"( invalidValueTreatment="asIs")", "2.0", scored},
      {"integer", "continuous", R"(<Interval closure="closedClosed" leftMargin="0" rightMargin="1"/>)",
       R"( invalidValueTreatment="returnInvalid")", "2.0", invalid},
      {"integer", "continuous", "",
       R"( outliers="asMissingValues" lowValue="0" highValue="1.5" missingValueReplacement="9")", "2.0",
       "1.0 2.0 2.0 2.0"},
      {"integer", "continuous", "", "", " 2E0 ", scored},
      {"double", "continuous", "", "", "2.0E0", scored},
      {"double", "continuous", "", "", " 2 ", scored},
      {"float", "continuous", "", "", "2.1", scored},
      // XSD boolean literals {true, false, 1, 0}; TRUE is none (D42; JPMML
      // reads it as true and gives 1.0 2.0), so asValue false.
      {"boolean", "categorical", "", "", "true", "1.0 2.0"},
      {"boolean", "categorical", "", "", "1", "1.0 2.0"},
      {"boolean", "categorical", "", R"( invalidValueTreatment="asValue" invalidValueReplacement="false")", "TRUE",
       "1.0 1.0"},
      // A categorical string's trailing blanks are not significant (P6.6;
      // JPMML keeps them, D49): "b " is b, "NA  " the marker; an empty or
      // blank cell is missing (D54; JPMML refuses it).
      {"string", "categorical", abc, "", "b ", "1.0 2.0 3.0"},
      {"string", "categorical", abc, R"( invalidValueTreatment="asValue" invalidValueReplacement="b")", "z",
       "1.0 2.0 3.0"},
      {"string", "categorical", abc + na, R"( missingValueReplacement="b")", "NA  ", "1.0 2.0 3.0"},
      {"string", "categorical", abc, R"( missingValueReplacement="b")", "", "1.0 2.0 3.0"},
      {"string", "categorical", abc, R"( missingValueReplacement="b")", "   ", "1.0 2.0 3.0"},
      // Missing cells: a marker, an empty cell (D54; JPMML refuses it), an
      // absent one, each replaced by 8.
      {"double", "continuous", na, R"( missingValueReplacement="8")", "NA", replaced},
      {"double", "continuous", "", R"( missingValueReplacement="8")", "", replaced},
      {"double", "continuous", "", R"( missingValueReplacement="8")", "ABSENT", replaced},
      // An invalid cell under each invalidValueTreatment: returnInvalid, by
      // default or written, makes every record an invalid result (D65, D74);
      // asIs keeps 20; asValue 9; asMissing the replacement 8.
      {"double", "continuous", iv, "", "20", invalid},
      {"double", "continuous", iv, R"( invalidValueTreatment="returnInvalid")", "20", invalid},
      {"double", "continuous", iv, R"( invalidValueTreatment="asIs")", "20", "1.0 1.0 3.0 3.0"},
      {"double", "continuous", iv, R"( invalidValueTreatment="asValue" invalidValueReplacement="9")", "20", replaced},
      {"double", "continuous", iv, R"( invalidValueTreatment="asMissing" missingValueReplacement="8")", "20", replaced},
      // A malformed cell: a load error under returnInvalid and asIs (P6.24
      // (a); JPMML fails every evaluation), replaced under asValue, asMissing.
      {"double", "continuous", "", "", "abc", "LOAD \"abc\" is not a valid double"},
      {"double", "continuous", "", R"( invalidValueTreatment="asIs")", "abc", "LOAD \"abc\" is not a valid double"},
      {"double", "continuous", "", R"( invalidValueTreatment="asValue" invalidValueReplacement="9")", "abc", replaced},
      {"double", "continuous", "", R"( invalidValueTreatment="asMissing" missingValueReplacement="8")", "abc",
       replaced},
      // An outlier takes its bound.
      {"double", "continuous", "", R"( outliers="asExtremeValues" lowValue="0" highValue="4")", "20",
       "1.0 1.0 2.0 2.0"},
  };
  for (const Case& c : cases) {
    std::vector<std::string> queries = {"0", "2", "4", "8"};
    if (c.type == "boolean") queries = {"false", "true"};
    if (c.type == "string") queries = {"a", "b", "c"};
    const std::string direct = outcome(knn(false, c.type, c.optype, c.values, c.attrs, c.cell), queries);
    const std::string derived = outcome(knn(true, c.type, c.optype, c.values, c.attrs, c.cell), queries);
    if (direct != c.expected || derived != c.expected)
      std::cerr << "  knn cell " << c.type << " \"" << c.cell << "\"" << c.attrs << ": direct " << direct
                << ", derived " << derived << ", expected " << c.expected << "\n";
    CHECK(direct == c.expected);
    CHECK(derived == c.expected);
  }
}

// Design item P6.39 (closes B106; D84). One entry per class in every table of
// a model's classes: two RegressionTables, two ScoreDistributions of a Node,
// two NeuralOutputs, two TargetValues of a Target or two PCells of one
// parameter that name one class (the same text, or two texts of one value of
// a non-string target: "0" and "-0", "1" and "1.0", "true" and "1", "NaN"
// twice) are a load error, E-KEY-DUPLICATE naming the class and both entries.
// Regression.html: "each one must have the attribute targetCategory defined
// with a unique value"; TreeModel.html: "each entry of the enumeration is
// stored in one ScoreDistribution element"; GeneralRegression.html: "The
// optional targetCategory and required parameterName attributes determine
// the cell's location in the Parameter matrix". Base f0f3181 loaded them all:
// RegressionTables "0" (x), "0" (intercept 0.5), "1" gave at x = 2 P(0)
// 0.16425 from the last table only and P(1) 0.09962, the softmax counting
// both tables of 0 (probe p6k/p6_39_duplicate_regression_classes/probe/
// reg_00.pmml; JPMML 1.7.7 loads it and keeps the last table: 0.62246,
// 0.37754); ScoreDistributions a 1, a 2, b 3 gave P(a) 1/3 beside P(b) 1/2
// (JPMML refuses: "Value for key "a" has already been defined"); the
// NeuralOutputs as the RegressionTables (JPMML refuses); TargetValues a 0.3,
// a 0.2, b 0.5 gave the priors P(a) 0.2, P(b) 0.5; PCells of one parameter
// the last beta (JPMML alike). Since P6.37 two texts of one value had their
// probabilities added (B105): a load error now, as decision (12u) asks
// ("duplicates under each place's existing duplicate rule").
static void one_entry_per_class() {
  const auto dd = [](const std::string& y_type) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" optype="categorical" dataType=")" +
           y_type + R"("/>
  </DataDictionary>)";
  };
  const std::string mining =
      R"(<MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>)";
  const auto regression = [&](const std::string& y_type, const std::vector<std::string>& classes) {
    std::string tables;
    for (std::size_t i = 0; i < classes.size(); i++)
      tables += R"(<RegressionTable intercept=")" + std::string(i == 1 ? "0.5" : "0") + R"(" targetCategory=")" +
                classes[i] + R"(">)" + (i == 0 ? R"(<NumericPredictor name="x" coefficient="1"/>)" : "") +
                "</RegressionTable>";
    return dd(y_type) + R"(<RegressionModel functionName="classification" normalizationMethod="softmax">)" + mining +
           tables + "</RegressionModel></PMML>";
  };
  const auto twice = [](const std::string& error, const std::string& what) {
    return contains(error, "E-KEY-DUPLICATE") && contains(error, what) && contains(error, "P6.39, D84");
  };

  // RegressionTables: the probe of the item, one text twice.
  CHECK(twice(load_error(regression("double", {"0", "0", "1"})), "RegressionModel: RegressionTables 1 and 2 name "
                                                                  "class \"0\" twice (Regression.html"));
  CHECK(twice(load_error(regression("string", {"a", "b", "a"})), "RegressionTables 1 and 3 name class \"a\" twice"));
  // Two texts of one value (P6.37 merged them, B105).
  CHECK(twice(load_error(regression("double", {"0", "-0", "1"})),
              "RegressionTables 1 and 2 name class \"0\" twice (written \"0\" and \"-0\")"));
  CHECK(twice(load_error(regression("integer", {"1", "2", "1.0"})),
              "RegressionTables 1 and 3 name class \"1\" twice (written \"1\" and \"1.0\")"));
  CHECK(twice(load_error(regression("double", {"1", "1e0", "2"})), "(written \"1\" and \"1e0\")"));
  CHECK(twice(load_error(regression("float", {"0.1", "0.100000001", "2"})), "(written \"0.1\" and \"0.100000001\")"));
  CHECK(twice(load_error(regression("boolean", {"true", "1"})), "(written \"true\" and \"1\")"));
  CHECK(twice(load_error(regression("double", {"NaN", "1", "NaN"})), "RegressionTables 1 and 3 name class \"NaN\""));
  // Two texts of NaN (XSD whitespace collapse: " NaN" is NaN): one value
  // (Second Edition §3.2.5, "there is only one NaN").
  CHECK(twice(load_error(regression("double", {"NaN", " NaN", "1"})), "(written \"NaN\" and \" NaN\")"));
  // The document of P6.37's fix_negative_zero_class_regression_tables
  // before this item: 0, -0, 1, 1.0, 2.
  CHECK(twice(load_error(regression("double", {"0", "-0", "1", "1.0", "2"})),
              "RegressionTables 1 and 2 name class \"0\" twice (written \"0\" and \"-0\")"));
  // Distinct classes load: a string target's "1" and "1.0" are two, a double
  // target's 0.1 and 0.100000001 two as well, and so are a float's 0.1 and
  // 0.2; the probabilities of the probe written once sum to 1.
  CHECK(loads(regression("string", {"1", "1.0", "a"})));
  CHECK(loads(regression("double", {"0.1", "0.100000001", "2"})));
  CHECK(loads(regression("float", {"0.1", "0.2"})));
  CHECK(loads(regression("double", {"INF", "-INF", "NaN"})));
  {
    const std::string path = write_document(regression("double", {"0", "1"}));
    cpmml::Model model(path, false);
    std::remove(path.c_str());
    cpmml::Input in;
    in["x"] = std::string("2");
    double sum = 0;
    for (const auto& [cls, p] : model.evaluate(in).distribution()) sum += p;
    CHECK(std::fabs(sum - 1) < 1e-12);
  }

  // A Node's ScoreDistributions (named by the Node's id when it has one).
  const auto tree = [&](const std::string& y_type, const std::string& id, const std::vector<std::string>& classes) {
    std::string sds;
    for (std::size_t i = 0; i < classes.size(); i++)
      sds += R"(<ScoreDistribution value=")" + classes[i] + R"(" recordCount=")" + std::to_string(i + 1) + R"("/>)";
    return dd(y_type) + R"(<TreeModel functionName="classification">)" + mining + R"(<Node score=")" + classes[0] +
           R"(")" + (id.empty() ? "" : R"( id=")" + id + R"(")") + "><True/>" + sds + "</Node></TreeModel></PMML>";
  };
  CHECK(twice(load_error(tree("string", "n1", {"a", "a", "b"})),
              "TreeModel: Node \"n1\" ScoreDistributions 1 and 2 name class \"a\" twice (TreeModel.html"));
  CHECK(twice(load_error(tree("string", "", {"a", "b", "a"})), "a Node's ScoreDistributions 1 and 3 name class \"a\""));
  CHECK(twice(load_error(tree("double", "n1", {"0", "-0.0", "1"})), "(written \"0\" and \"-0.0\")"));
  CHECK(loads(tree("double", "n1", {"0", "1", "2"})));
  CHECK(loads(tree("string", "n1", {"a", "b"})));

  // The NeuralOutputs (the document of P6.37's fix_negative_zero_class_neural
  // before this item: 0, -0, 1, 1.0, 2).
  const auto neural = [&](const std::string& y_type, const std::vector<std::string>& classes) {
    std::string neurons, outputs;
    for (std::size_t i = 0; i < classes.size(); i++) {
      const std::string id = "n" + std::to_string(i);
      neurons += R"(<Neuron id=")" + id + R"(" bias="0"><Con from="i" weight="1"/></Neuron>)";
      outputs += R"(<NeuralOutput outputNeuron=")" + id + R"("><DerivedField optype="categorical" dataType=")" +
                 y_type + R"("><NormDiscrete field="y" value=")" + classes[i] +
                 R"("/></DerivedField></NeuralOutput>)";
    }
    return dd(y_type) + R"(<NeuralNetwork functionName="classification" activationFunction="identity">)" + mining +
           R"(<NeuralInputs><NeuralInput id="i"><DerivedField optype="continuous" dataType="double"><FieldRef field="x"/></DerivedField></NeuralInput></NeuralInputs>)"
           R"(<NeuralLayer normalizationMethod="softmax">)" +
           neurons + "</NeuralLayer><NeuralOutputs>" + outputs + "</NeuralOutputs></NeuralNetwork></PMML>";
  };
  CHECK(twice(load_error(neural("string", {"a", "a", "b"})),
              "NeuralNetwork: NeuralOutputs of field \"y\" 1 and 2 name class \"a\" twice (NeuralNetwork.html"));
  CHECK(twice(load_error(neural("double", {"0", "-0", "1", "1.0", "2"})), "(written \"0\" and \"-0\")"));
  CHECK(loads(neural("double", {"0", "1", "2"})));
  // The NeuralOutputs are grouped by NormDiscrete@field: two target fields
  // y1 and y2 that share the classes a and b are no duplicate (NeuralNetwork
  // .html: "the corresponding target fields"; JPMML 1.7.7 scores this
  // document, y1 = a, y2 = a at x = 2; probe p6k/p6_39_duplicate_regression_classes/v/pr/nn2.pmml).
  // One class twice within one field still is, numbered among that field's
  // NormDiscrete outputs, and compared by that field's dataType.
  const auto neural2 = [&](const std::string& y2_type, const std::vector<std::pair<std::string, std::string>>& outs) {
    std::string neurons, outputs;
    for (std::size_t i = 0; i < outs.size(); i++) {
      const std::string id = "n" + std::to_string(i);
      neurons += R"(<Neuron id=")" + id + R"(" bias="0"><Con from="i" weight="1"/></Neuron>)";
      outputs += R"(<NeuralOutput outputNeuron=")" + id + R"("><DerivedField optype="categorical" dataType="string">)"
                 R"(<NormDiscrete field=")" + outs[i].first + R"(" value=")" + outs[i].second +
                 R"("/></DerivedField></NeuralOutput>)";
    }
    return std::string(R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y1" optype="categorical" dataType="string"/>
    <DataField name="y2" optype="categorical" dataType=")") +
           y2_type + R"("/>
  </DataDictionary><NeuralNetwork functionName="classification" activationFunction="identity">)"
                     R"(<MiningSchema><MiningField name="x"/><MiningField name="y1" usageType="target"/>)"
                     R"(<MiningField name="y2" usageType="target"/></MiningSchema>)"
                     R"(<NeuralInputs><NeuralInput id="i"><DerivedField optype="continuous" dataType="double"><FieldRef field="x"/></DerivedField></NeuralInput></NeuralInputs>)"
                     R"(<NeuralLayer normalizationMethod="softmax">)" +
           neurons + "</NeuralLayer><NeuralOutputs>" + outputs + "</NeuralOutputs></NeuralNetwork></PMML>";
  };
  CHECK(loads(neural2("string", {{"y1", "a"}, {"y1", "b"}, {"y2", "a"}, {"y2", "b"}})));
  CHECK(twice(load_error(neural2("string", {{"y1", "a"}, {"y2", "a"}, {"y1", "b"}, {"y2", "a"}})),
              "NeuralNetwork: NeuralOutputs of field \"y2\" 1 and 2 name class \"a\" twice"));
  CHECK(twice(load_error(neural2("double", {{"y1", "0"}, {"y2", "0"}, {"y1", "-0"}, {"y2", "-0"}})),
              "NeuralOutputs of field \"y2\" 1 and 2 name class \"0\" twice (written \"0\" and \"-0\")"));
  // y1 is a string field: its "0" and "-0" are two classes although y2 is a double.
  CHECK(loads(neural2("double", {{"y1", "0"}, {"y1", "-0"}, {"y2", "1"}})));

  // A Target's TargetValues (a TargetValue without a value names no class).
  const auto targets = [&](const std::string& y_type, const std::string& values) {
    return dd(y_type) + R"(<TreeModel functionName="classification">)" + mining + "<Targets><Target field=\"y\">" +
           values +
           R"(</Target></Targets><Node score="a"><True/><Node score="b"><SimplePredicate field="x" operator="greaterThan" value="0"/></Node></Node></TreeModel></PMML>)";
  };
  CHECK(twice(load_error(targets("string", R"(<TargetValue value="a" priorProbability="0.3"/>)"
                                           R"(<TargetValue value="a" priorProbability="0.2"/>)"
                                           R"(<TargetValue value="b" priorProbability="0.5"/>)")),
              "Targets: Target \"y\" TargetValues 1 and 2 name class \"a\" twice (Targets.html"));
  CHECK(twice(load_error(targets("integer", R"(<TargetValue value="1" priorProbability="0.5"/>)"
                                            R"(<TargetValue value="1.0" priorProbability="0.5"/>)")),
              "(written \"1\" and \"1.0\")"));
  CHECK(loads(targets("string", R"(<TargetValue value="a" priorProbability="0.5"/>)"
                                R"(<TargetValue value="b" priorProbability="0.5"/>)")));
  CHECK(loads(targets("string", R"(<TargetValue displayValue="A"/><TargetValue displayValue="B"/>)")));

  // PCells of one parameter: one class twice, and one shared beta (no
  // targetCategory) twice; one class in two parameters loads. (JPMML 1.7.7
  // loads both duplicates: the class twice keeps the last beta, as base did;
  // the shared beta twice predicts a, c at x = 1, -1 where base, keeping the
  // last, predicted b, b: probe/grm_aa.pmml, probe/grm_ord2.pmml.)
  const auto grm = [&](const std::string& cells) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" optype="categorical" dataType="string"><Value value="a"/><Value value="b"/><Value value="c"/></DataField>
  </DataDictionary>
  <GeneralRegressionModel modelType="multinomialLogistic" functionName="classification">)" +
           mining + R"(<ParameterList><Parameter name="p0"/><Parameter name="p1"/></ParameterList>
    <CovariateList><Predictor name="x"/></CovariateList>
    <PPMatrix><PPCell value="1" predictorName="x" parameterName="p1"/></PPMatrix>
    <ParamMatrix>)" +
           cells + "</ParamMatrix></GeneralRegressionModel></PMML>";
  };
  const std::string pcell_ok = R"(<PCell parameterName="p0" targetCategory="a" beta="0"/>)"
                               R"(<PCell parameterName="p1" targetCategory="a" beta="1"/>)"
                               R"(<PCell parameterName="p0" targetCategory="b" beta="0.25"/>)";
  CHECK(loads(grm(pcell_ok)));
  CHECK(twice(load_error(grm(pcell_ok + R"(<PCell parameterName="p0" targetCategory="a" beta="0.5"/>)")),
              "GeneralRegressionModel: PCells of parameter \"p0\" name class \"a\" twice (GeneralRegression.html"));
  const auto ordinal = [&](const std::string& cells) {
    std::string d = grm(cells);
    const std::string from = R"(modelType="multinomialLogistic")";
    d.replace(d.find(from), from.size(), R"(modelType="ordinalMultinomial" cumulativeLink="logit")");
    return d;
  };
  const std::string shared = R"(<PCell parameterName="p0" targetCategory="a" beta="-1"/>)"
                             R"(<PCell parameterName="p0" targetCategory="b" beta="1"/>)"
                             R"(<PCell parameterName="p1" beta="0.5"/>)";
  CHECK(loads(ordinal(shared)));
  CHECK(twice(load_error(ordinal(shared + R"(<PCell parameterName="p1" beta="0.25"/>)")),
              "PCells of parameter \"p1\" without targetCategory twice"));

  // Not a table: one score on two Nodes.
  CHECK(loads(dd("string") + R"(<TreeModel functionName="classification">)" + mining +
              R"(<Node><True/><Node score="a"><SimplePredicate field="x" operator="greaterThan" value="0"/></Node>)"
              R"(<Node score="a"><True/></Node></Node></TreeModel></PMML>)"));
}

// Design item P6.40 (decision (14w), B108-B110, D87, D88): the silent merges
// P6.39 left are load errors under its rule (one entry per value, the same
// text or two texts of one value of the type). Probes
// p6l/p6_40_duplicate_category_merges/probe, JPMML 1.7.7: it loads every
// SupportVectorMachine and CategoricalPredictor case (D87, D88) and refuses
// two Targets of one field.
static void duplicate_category_merges() {
  const auto dd = [](const std::string& y_type, const std::string& y_values) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" optype="categorical" dataType=")" +
           y_type + "\">" + y_values + "</DataField>\n  </DataDictionary>";
  };
  const std::string mining =
      R"(<MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>)";
  const auto error_is = [](const std::string& error, const std::string& what, const std::string& rule) {
    return contains(error, "E-KEY-DUPLICATE: ") && contains(error, what) && contains(error, rule);
  };

  // SupportVectorMachine: machines (targetCategory, alternateTargetCategory
  // or absent) with absoluteValue b; value x + b.
  struct Machine {
    std::string target;
    std::optional<std::string> alternate;
    std::string b;
  };
  const auto svm = [&](const std::string& y_type, const std::string& y_values, const std::vector<Machine>& machines,
                       const std::string& method = "OneAgainstOne", const std::string& model_attrs = "") {
    std::string m;
    for (const auto& machine : machines)
      m += R"(<SupportVectorMachine targetCategory=")" + machine.target + "\"" +
           (machine.alternate ? R"( alternateTargetCategory=")" + *machine.alternate + "\"" : std::string()) +
           R"(><SupportVectors numberOfSupportVectors="1"><SupportVector vectorId="1"/></SupportVectors><Coefficients numberOfCoefficients="1" absoluteValue=")" +
           machine.b + R"("><Coefficient value="1"/></Coefficients></SupportVectorMachine>)";
    return dd(y_type, y_values) + R"(<SupportVectorMachineModel functionName="classification" classificationMethod=")" +
           method + "\"" + model_attrs + ">" + mining +
           R"(<LinearKernelType/><VectorDictionary numberOfVectors="1"><VectorFields numberOfFields="1"><FieldRef field="x"/></VectorFields><VectorInstance id="1"><Array type="real" n="1">1</Array></VectorInstance></VectorDictionary>)" +
           m + "</SupportVectorMachineModel></PMML>";
  };
  const std::string ab = R"(<Value value="a"/><Value value="b"/>)";
  const std::string pair = "targetCategory and alternateTargetCategory name class ";
  const std::string svm_rule = "two classes per machine: P6.40, D87";
  // A binary machine of one class (svm_bin_aa: base and JPMML predict a
  // whatever x, P(a) 1.0).
  CHECK(error_is(load_error(svm("string", ab, {{"a", "a", "0.25"}})),
                 "SupportVectorMachineModel: SupportVectorMachine 1's " + pair + "\"a\" of target \"y\" twice (Support",
                 svm_rule));
  // One-against-one, the second machine (svm_ovo_aa).
  CHECK(error_is(load_error(svm("string", ab + R"(<Value value="c"/>)",
                                {{"a", "b", "0.25"}, {"a", "a", "-0.5"}, {"b", "c", "0.1"}})),
                 "SupportVectorMachine 2's " + pair + "\"a\"", svm_rule));
  // Two texts of one value: an integer's 1 and 1.0, a double's 0 and -0, a
  // boolean's true and 1, a float's 0.1 and 0.100000001, NaN twice.
  CHECK(error_is(load_error(svm("integer", "", {{"1", "1.0", "0.25"}})),
                 pair + "\"1\" of target \"y\" twice (written \"1\" and \"1.0\")", svm_rule));
  CHECK(error_is(load_error(svm("double", "", {{"0", "-0", "0.25"}})), "(written \"0\" and \"-0\")", svm_rule));
  CHECK(error_is(load_error(svm("boolean", "", {{"true", "1", "0.25"}})), "(written \"true\" and \"1\")", svm_rule));
  CHECK(error_is(load_error(svm("float", "", {{"0.1", "0.100000001", "0.25"}})), "(written \"0.1\"", svm_rule));
  CHECK(error_is(load_error(svm("double", "", {{"NaN", "NaN", "0.25"}})), pair + "\"NaN\"", svm_rule));
  // alternateBinaryTargetCategory supplying the targetCategory (svm_altbin).
  CHECK(error_is(load_error(svm("string", ab, {{"a", std::nullopt, "0.25"}}, "OneAgainstOne",
                                R"( alternateBinaryTargetCategory="a")")),
                 pair + "\"a\"", svm_rule));
  // Trailing blanks: P6.28's message, first.
  CHECK(contains(load_error(svm("string", ab, {{"a", "a ", "0.25"}})), "of the categorical string target once read"));
  // Loads: two classes, a string target's 1 and 1.0, a double's 0.1 and 0.2.
  CHECK(loads(svm("string", ab, {{"a", "b", "0.25"}})));
  CHECK(loads(svm("string", "", {{"1", "1.0", "0.25"}})));
  CHECK(loads(svm("double", "", {{"0.1", "0.2", "0.25"}})));
  CHECK(loads(svm("float", "", {{"0.1", "0.2", "0.25"}})));
  CHECK(loads(svm("string", ab + R"(<Value value="c"/>)", {{"a", "b", "0.25"}, {"a", "c", "-0.5"}, {"b", "c", "0.1"}})));
  // One-against-one across machines keeps P6.37's rewrite: 0 and -0 in two
  // machines are one class (B104), not an error.
  CHECK(loads(svm("double", "", {{"0", "1", "0.25"}, {"-0", "2", "-0.5"}, {"1", "2", "0.1"}})));
  {
    cpmml::Model model = load(svm("string", ab, {{"a", "b", "0.25"}}));
    CHECK(model.evaluate({{"x", "2"}}).as_string() == "b");  // svm_bin_ab: JPMML b, a, b at x = 2, -2, 0
    CHECK(model.evaluate({{"x", "-2"}}).as_string() == "a");
  }

  // One-against-all: one machine per class (svm_ova_aa: base and JPMML
  // predict a, P(a) the last machine's 1.5 at x = 2 in base).
  const std::string ova_rule = "one machine per class: P6.40, D87";
  CHECK(error_is(load_error(svm("string", ab, {{"a", std::nullopt, "0.25"}, {"a", std::nullopt, "-0.5"},
                                               {"b", std::nullopt, "0.1"}},
                                "OneAgainstAll")),
                 "SupportVectorMachineModel: SupportVectorMachines 1 and 2 name class \"a\" of target \"y\" twice "
                 "(SupportVectorMachine.html, one-against-all",
                 ova_rule));
  CHECK(error_is(load_error(svm("integer", "", {{"1", std::nullopt, "0.25"}, {"2", std::nullopt, "0.1"},
                                                {"1.0", std::nullopt, "-0.5"}},
                                "OneAgainstAll")),
                 "SupportVectorMachines 1 and 3 name class \"1\" of target \"y\" twice (written \"1\" and \"1.0\")",
                 ova_rule));
  CHECK(loads(svm("string", ab, {{"a", std::nullopt, "0.25"}, {"b", std::nullopt, "0.1"}}, "OneAgainstAll")));
  // An alternateTargetCategory on a one-against-all machine is not read as
  // a second class of the machine.
  CHECK(loads(svm("string", ab, {{"a", "a", "0.25"}, {"b", "b", "0.1"}}, "OneAgainstAll")));
  {
    cpmml::Model model =
        load(svm("string", ab, {{"a", std::nullopt, "0.25"}, {"b", std::nullopt, "0.1"}}, "OneAgainstAll"));
    CHECK(model.evaluate({{"x", "2"}}).as_string() == "b");  // the smallest value wins (maxWins false)
  }

  // CategoricalPredictor: one per value of its field in one RegressionTable.
  const auto cp = [&](const std::string& c_type, const std::vector<std::pair<std::string, std::string>>& predictors,
                      const std::string& second_table = "") {
    std::string t;
    for (const auto& [value, coefficient] : predictors)
      t += R"(<CategoricalPredictor name="c" value=")" + value + R"(" coefficient=")" + coefficient + "\"/>";
    std::string tables = R"(<RegressionTable intercept="0">)" + t + "</RegressionTable>";
    std::string function = "regression", target = R"(optype="continuous" dataType="double")";
    if (!second_table.empty()) {
      tables = R"(<RegressionTable intercept="0" targetCategory="p">)" + second_table + "</RegressionTable>" +
               R"(<RegressionTable intercept="0" targetCategory="q">)" + t + "</RegressionTable>";
      function = "classification";
      target = R"(optype="categorical" dataType="string")";
    }
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="c" optype="categorical" dataType=")" +
           c_type + R"("/>
    <DataField name="y" )" +
           target + R"(/>
  </DataDictionary>
  <RegressionModel functionName=")" +
           function + "\"" + (second_table.empty() ? "" : R"( normalizationMethod="softmax")") +
           R"(><MiningSchema><MiningField name="c"/><MiningField name="y" usageType="target"/></MiningSchema>)" +
           tables + "</RegressionModel></PMML>";
  };
  const std::string cp_rule = "one entry per value: P6.40, D88";
  // cp_aa: base 2.0 at c = a (the last), JPMML 1.0 (the first).
  CHECK(error_is(load_error(cp("string", {{"a", "1"}, {"a", "2"}, {"b", "4"}})),
                 "RegressionModel: RegressionTable 1 CategoricalPredictors 1 and 2 of field \"c\" name value \"a\" "
                 "twice (Regression.html: \"it must not have multiple CategoricalPredictors with the same pair of "
                 "name and value\"",
                 cp_rule));
  CHECK(error_is(load_error(cp("integer", {{"1", "1"}, {"2", "4"}, {"1.0", "2"}})),
                 "CategoricalPredictors 1 and 3 of field \"c\" name value \"1\" twice (written \"1\" and \"1.0\")",
                 cp_rule));
  CHECK(error_is(load_error(cp("double", {{"0", "1"}, {"-0", "2"}})), "(written \"0\" and \"-0\")", cp_rule));
  CHECK(error_is(load_error(cp("boolean", {{"true", "1"}, {"1", "2"}})), "(written \"true\" and \"1\")", cp_rule));
  CHECK(error_is(load_error(cp("float", {{"0.1", "1"}, {"0.100000001", "2"}})), "(written \"0.1\"", cp_rule));
  CHECK(error_is(load_error(cp("double", {{"NaN", "1"}, {"2", "4"}, {"NaN", "2"}})),
                 "CategoricalPredictors 1 and 3 of field \"c\" name value \"NaN\" twice", cp_rule));
  // The second RegressionTable's, numbered so.
  CHECK(error_is(load_error(cp("string", {{"a", "1"}, {"a", "2"}}, R"(<CategoricalPredictor name="c" value="a" coefficient="1"/>)")),
                 "RegressionTable 2 CategoricalPredictors 1 and 2", cp_rule));
  // Loads: one value per entry; one value in two tables; a string field's 1
  // and 1.0; P6.6b's distinct guard keeps "a" and "a " apart (cp_blank: base
  // and JPMML 1.0 at c = a).
  CHECK(loads(cp("string", {{"a", "1"}, {"b", "4"}})));
  CHECK(loads(cp("string", {{"a", "1"}}, R"(<CategoricalPredictor name="c" value="a" coefficient="1"/>)")));
  CHECK(loads(cp("string", {{"1", "1"}, {"1.0", "2"}})));
  CHECK(loads(cp("double", {{"0.1", "1"}, {"0.2", "2"}, {"NaN", "3"}})));
  {
    cpmml::Model model = load(cp("string", {{"a", "1"}, {"a ", "2"}, {"b", "4"}}));
    CHECK(model.evaluate({{"c", "a"}}).as_double() == 1.0);
    CHECK(model.evaluate({{"c", "b"}}).as_double() == 4.0);
  }

  // Targets: one Target per field (tv_two_targets: base read the first and
  // dropped the second; JPMML refuses, "Element Target is not valid").
  const auto targets = [&](const std::string& t) {
    return dd("string", ab) + R"(<TreeModel functionName="classification">)" + mining + "<Targets>" + t +
           R"(</Targets><Node score="a"><True/><Node score="b"><SimplePredicate field="x" operator="greaterThan" value="0"/></Node></Node></TreeModel></PMML>)";
  };
  const std::string tv = R"(<TargetValue value="a" priorProbability="0.3"/><TargetValue value="b" priorProbability="0.7"/>)";
  CHECK(error_is(load_error(targets("<Target field=\"y\">" + tv + "</Target><Target field=\"y\">" + tv + "</Target>")),
                 "Targets: Targets 1 and 2 name field \"y\" twice (Targets.html", "one Target per field: P6.40"));
  CHECK(error_is(load_error(targets("<Target>" + tv + "</Target><Target field=\"y\"/>")),
                 "Targets: Targets 1 and 2 name field \"y\" twice", "one Target per field: P6.40"));
  CHECK(loads(targets("<Target field=\"y\">" + tv + "</Target>")));
  // A Target's TargetValues: already P6.39's rule, the identity of (12u),
  // (h) and (n) included.
  const auto values = [&](const std::string& y_type, const std::string& t) {
    return dd(y_type, "") + R"(<TreeModel functionName="classification">)" + mining + "<Targets><Target field=\"y\">" +
           t + R"(</Target></Targets><Node score="1"><True/></Node></TreeModel></PMML>)";
  };
  CHECK(contains(load_error(values("boolean", R"(<TargetValue value="true" priorProbability="0.3"/><TargetValue value="1" priorProbability="0.7"/>)")),
                 "TargetValues 1 and 2 name class \"true\" twice (written \"true\" and \"1\")"));
  CHECK(contains(load_error(values("double", R"(<TargetValue value="0" priorProbability="0.3"/><TargetValue value="-0" priorProbability="0.7"/>)")),
                 "TargetValues 1 and 2 name class \"0\" twice (written \"0\" and \"-0\")"));
  CHECK(contains(load_error(values("string", R"(<TargetValue value="a" priorProbability="0.3"/><TargetValue value="a " priorProbability="0.7"/>)")),
                 "E-KEY-DUPLICATE: TargetValue \"a \" and \"a\""));
}

// Design item P6.42 (D90): the Target applied to the prediction is the one of
// the model's target field (Targets.html: min, max, the rescaling and
// castInteger transform "the predicted value"; priorProbability "is used if
// the prediction logic itself did not produce a result"). get_target read the
// first Target whatever its field. Probes p6m/p6_42_get_target_field/probe*,
// JPMML 1.7.7 (it ignores every Target but the one of the target field, a
// Target without field included, D90). The fixtures fix_target_field_* cover
// the scored cases; these are the load-time ones.
static void target_of_prediction() {
  const auto doc = [](const std::string& dictionary, const std::string& mining, const std::string& targets) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" optype="categorical" dataType="string"><Value value="a"/><Value value="b"/></DataField>)" +
           dictionary + R"(
  </DataDictionary>
  <TreeModel functionName="classification" noTrueChildStrategy="returnNullPrediction"><MiningSchema><MiningField name="x"/>)" +
           mining + "</MiningSchema><Targets>" + targets +
           R"(</Targets><Node><True/><Node score="a"><SimplePredicate field="x" operator="greaterThan" value="0"/></Node></Node></TreeModel></PMML>)";
  };
  const std::string target = R"(<MiningField name="y" usageType="target"/>)";
  const std::string w = R"(<DataField name="w" optype="categorical" dataType="string"/>)";
  const std::string a = R"(<TargetValue value="a" priorProbability="0.6"/><TargetValue value="b" priorProbability="0.4"/>)";
  const std::string b = R"(<TargetValue value="b" priorProbability="0.7"/><TargetValue value="a" priorProbability="0.3"/>)";
  const cpmml::Input below{{"x", "-2"}};  // no Node predicts: the priors do
  const auto predicts = [&](const std::string& document) {
    cpmml::Model model = load(document);
    const auto result = model.evaluate(below);
    return result.empty() ? std::string("N/A") : result.as_string();
  };
  // A target MiningField: its Target, wherever it is, or the Target without
  // field; a Target of another field, an input (x) or a DataField outside the
  // MiningSchema (w), is not applied, also when it is the only one.
  CHECK(predicts(doc("", target, "<Target field=\"x\">" + a + "</Target><Target field=\"y\">" + b + "</Target>")) == "b");
  CHECK(predicts(doc("", target, "<Target field=\"y\">" + b + "</Target><Target field=\"x\">" + a + "</Target>")) == "b");
  CHECK(predicts(doc("", target, "<Target field=\"x\">" + a + "</Target><Target>" + b + "</Target>")) == "b");
  CHECK(predicts(doc("", target, "<Target field=\"x\">" + a + "</Target>")) == "N/A");
  CHECK(predicts(doc(w, target, "<Target field=\"w\">" + a + "</Target>")) == "N/A");
  // No target MiningField: the Target without field; else the one Target of a
  // field the MiningSchema does not list (y); an input's Target (x) is not
  // applied; two such Targets leave the target undetermined, none applies.
  CHECK(predicts(doc("", "", "<Target field=\"y\">" + a + "</Target><Target>" + b + "</Target>")) == "b");
  CHECK(predicts(doc("", "", "<Target field=\"x\">" + a + "</Target><Target field=\"y\">" + b + "</Target>")) == "b");
  CHECK(predicts(doc("", "", "<Target field=\"x\">" + a + "</Target>")) == "N/A");
  CHECK(predicts(doc(w, "", "<Target field=\"w\">" + a + "</Target><Target field=\"y\">" + b + "</Target>")) == "N/A");
  // Two target MiningFields: the model's target is the first in document
  // order (MiningSchema::get_target; the binder's too, so its
  // W-TARGET-IGNORED names the Target the engine drops); JPMML 1.7.7 refuses
  // such a model. Both orders, so that no other order passes.
  const std::string z = R"(<DataField name="z" optype="categorical" dataType="string"><Value value="a"/><Value value="b"/></DataField>)";
  const std::string yz = target + R"(<MiningField name="z" usageType="target"/>)";
  const std::string zy = R"(<MiningField name="z" usageType="target"/>)" + target;
  CHECK(predicts(doc(z, yz, "<Target field=\"y\">" + b + "</Target>")) == "b");
  CHECK(predicts(doc(z, yz, "<Target field=\"z\">" + b + "</Target>")) == "N/A");
  CHECK(predicts(doc(z, zy, "<Target field=\"z\">" + b + "</Target>")) == "b");
  CHECK(predicts(doc(z, zy, "<Target field=\"y\">" + b + "</Target>")) == "N/A");
  // The applied Target's own load errors apply to it wherever it stands (it
  // was never read when it came second: decision (14w), P6.39's D84), and a
  // Target that is not applied is not read as the target's.
  const std::string dup = R"(<TargetValue value="a" priorProbability="0.3"/><TargetValue value="a" priorProbability="0.7"/>)";
  CHECK(contains(load_error(doc("", target, "<Target field=\"x\"/><Target field=\"y\">" + dup + "</Target>")),
                 "E-KEY-DUPLICATE: Targets: Target \"y\" TargetValues 1 and 2 name class \"a\" twice"));
  CHECK(loads(doc("", target, "<Target field=\"x\">" + dup + "</Target><Target field=\"y\">" + b + "</Target>")));
  // A Target naming no field in scope: Targets.html, "The attribute field
  // must refer to a name of a DataField or DerivedField" (unchanged).
  CHECK(contains(load_error(doc("", target, "<Target field=\"zz\"/><Target field=\"y\">" + b + "</Target>")),
                 "E-SCOPE-UNRESOLVED"));

  // The model's target is its first target MiningField in document order
  // whatever field it names (bind::target_mining_field), one definition for
  // the engine and the binder: a segment's target MiningField d, a
  // DerivedField of its MiningModel (FieldScope.html: "The MiningSchema of a
  // particular model can refer to any fields available in the enclosing
  // scope of its parent model"), is the target its Targets describe. The
  // unverified P6.42 attempt took the engine's target from DataField
  // MiningFields only, so it ignored d's Target (8.0) where the binder applied
  // it (verifier probes ver/p q1-q3). JPMML 1.7.7 refuses the three ("Field
  // \"d\" is not defined", D90). x = 3.5: 2 x + 1 = 8.
  const auto segment = [](const std::string& mining, const std::string& targets) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
<DataDictionary><DataField name="x" optype="continuous" dataType="double"/><DataField name="y" optype="continuous" dataType="double"/></DataDictionary>
<MiningModel functionName="regression">
<MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>
<LocalTransformations><DerivedField name="d" optype="continuous" dataType="double"><FieldRef field="x"/></DerivedField></LocalTransformations>
<Segmentation multipleModelMethod="selectFirst"><Segment id="1"><True/>
<RegressionModel functionName="regression">
<MiningSchema><MiningField name="x"/>)" +
           mining + "</MiningSchema><Targets>" + targets + R"(</Targets>
<RegressionTable intercept="1"><NumericPredictor name="x" coefficient="2"/></RegressionTable>
</RegressionModel></Segment></Segmentation></MiningModel></PMML>)";
  };
  const auto scores = [&](const std::string& document) {
    cpmml::Model model = load(document);
    const auto result = model.evaluate(cpmml::Input{{"x", "3.5"}});
    return result.empty() ? std::string("N/A") : result.as_string();
  };
  const std::string d_target = R"(<MiningField name="d" usageType="target"/>)";
  const std::string d_predicted = R"(<MiningField name="d" usageType="predicted"/>)";
  const std::string y_target = R"(<MiningField name="y" usageType="target"/>)";
  // q1: d's Target applies (base 8ebfbc8 80.0 alike).
  CHECK(scores(segment(d_target, R"(<Target field="d" rescaleFactor="10"/>)")) == "80.0");
  // predicted, usageType's name before PMML 4.1, by the same rule.
  CHECK(scores(segment(d_predicted, R"(<Target field="d" rescaleFactor="10"/>)")) == "80.0");
  // q2: d's Target and a Target without field: both describe d (16b), the
  // first applies; it keeps loading as on base (P6.40's one-Target check
  // reads a Target without field as naming a DataField target only: As
  // built (P6.42) choice (e)), the binder warns on the other
  // (bind_report target-derived-without-field).
  CHECK(scores(segment(d_target, R"(<Target field="d" rescaleFactor="10"/><Target rescaleConstant="1"/>)")) == "80.0");
  CHECK(scores(segment(d_target, R"(<Target rescaleConstant="1"/><Target field="d" rescaleFactor="10"/>)")) == "9.0");
  // q3: target MiningFields d then y: the target is d, y's Target is not
  // applied (fixture fix_target_field_derived_first; base 80.0); y then d:
  // the target is y, its Target applies.
  CHECK(scores(segment(d_target + y_target, R"(<Target field="y" rescaleFactor="10"/>)")) == "8.0");
  CHECK(scores(segment(y_target + d_target, R"(<Target field="y" rescaleFactor="10"/>)")) == "80.0");
  CHECK(scores(segment(y_target + d_target, R"(<Target field="d" rescaleFactor="10"/>)")) == "8.0");

  // Two DataField target MiningFields and Targets "without field, then the
  // field of one of them" (verifier probes p6n/p6_42_get_target_field/myp
  // a1-a4): P6.40's one-Target check does not count the Target without field
  // as naming either (As built (P6.42), choice (f)), so all four load; base
  // 8ebfbc8 read it as naming a hash-order target, so a1 and a4 loaded (9.0)
  // and a2 and a3 were E-KEY-DUPLICATE. The first Target, without field,
  // applies (16b): 2 x + 1 + 1 = 9 at x = 3.5. JPMML 1.7.7 refuses the four
  // ("Expected 1 target field, got 2 target fields", D90).
  const auto two_targets = [](const std::string& mining, const std::string& field) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
<DataDictionary><DataField name="x" optype="continuous" dataType="double"/><DataField name="y1" optype="continuous" dataType="double"/><DataField name="y2" optype="continuous" dataType="double"/></DataDictionary>
<RegressionModel functionName="regression">
<MiningSchema><MiningField name="x"/>)" +
           mining + R"(</MiningSchema>
<Targets><Target rescaleConstant="1"/><Target field=")" +
           field + R"(" rescaleFactor="10"/></Targets>
<RegressionTable intercept="1"><NumericPredictor name="x" coefficient="2"/></RegressionTable>
</RegressionModel></PMML>)";
  };
  const std::string y1 = R"(<MiningField name="y1" usageType="target"/>)";
  const std::string y2 = R"(<MiningField name="y2" usageType="target"/>)";
  CHECK(scores(two_targets(y1 + y2, "y1")) == "9.0");  // a1
  CHECK(scores(two_targets(y1 + y2, "y2")) == "9.0");  // a2
  CHECK(scores(two_targets(y2 + y1, "y1")) == "9.0");  // a3
  CHECK(scores(two_targets(y2 + y1, "y2")) == "9.0");  // a4
  // One target MiningField: the Target without field names it (P6.40's
  // B110 rule, unchanged).
  CHECK(contains(load_error(two_targets(y1, "y1")), "E-KEY-DUPLICATE: Targets: Targets 1 and 2 name field \"y1\""));

  // A TextModel's target is its first target MiningField too (it took the
  // last): the prediction's name.
  const std::string text_model = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML version="4.4" xmlns="http://www.dmg.org/PMML-4_4"><Header/>
<DataDictionary><DataField name="review" optype="categorical" dataType="string"/>
<DataField name="sentiment" optype="categorical" dataType="string"><Value value="positive"/><Value value="negative"/></DataField>
<DataField name="other" optype="categorical" dataType="string"/></DataDictionary>
<TextModel functionName="classification" numberOfTerms="2" numberOfDocuments="2">
<MiningSchema><MiningField name="review"/><MiningField name="sentiment" usageType="predicted"/><MiningField name="other" usageType="target"/></MiningSchema>
<TextDictionary><Array n="2" type="string">good bad</Array></TextDictionary>
<TextCorpus><TextDocument id="1" name="p"/><TextDocument id="2" name="n"/></TextCorpus>
<DocumentTermMatrix><Matrix nbRows="2" nbCols="2"><MatCell row="1" col="1">1.0</MatCell><MatCell row="2" col="2">1.0</MatCell></Matrix></DocumentTermMatrix>
<TextModelNormalization localTermWeights="termFrequency" documentNormalization="cosine"/>
<TextModelSimiliarity similarityType="cosine"/>
<ClassLabels><Array n="2" type="string">positive negative</Array></ClassLabels>
</TextModel></PMML>)";
  CHECK(load(text_model).output_name() == "sentiment");
}

// P6.43 (B112, B113, D91): RegressionModel@normalizationMethod per
// Regression.html's "Valid combinations" table. Regression: none,
// softmax/logit, exp, probit, cloglog, loglog, cauchit ("regression other 1
// ERROR": simplemax); classification: every method but exp ("classification
// other any ERROR"; the link methods and softmax on any target as before,
// simplemax on any categorical or ordinal target, as softmax). Each pair
// built only the normalization of its own functionName after B112: simplemax
// under classification and exp under regression were refused because the
// other builder ran too. simplemax over a sum of 0 or an infinite sum gives
// no prediction (D91), and loglog is exp(-exp(-y)) (B113).
// P6.44 (B93): a classification residual needs "the predicted probability for
// the target value" (Output.html residual). A MiningModel `average` over
// segments without a distribution has no prediction (B94, closed by P6.45,
// D93; before it, the empty class with every probability 0.0); its residual
// without a value attribute names no target value, so it has no value, as
// base gave (the numeric residual of the empty class had none). The TreeModel without
// ScoreDistribution (the fixtures' case) is checked here once more, by the
// API, together with a regression TreeModel, whose residual is unchanged.
static void classification_residual_no_distribution() {
  const auto tree = [](const std::string& function, const std::string& score, const std::string& outputs) {
    return R"(<TreeModel functionName=")" + function +
           R"("><MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>)" +
           outputs + R"(<Node score=")" + score + R"("><True/></Node></TreeModel>)";
  };
  const std::string head = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary><DataField name="x" optype="continuous" dataType="double"/>)";
  const std::string cat_y =
      R"(<DataField name="y" optype="categorical" dataType="integer"><Value value="1"/><Value value="2"/></DataField></DataDictionary>)";
  const std::string residual =
      R"(<Output><OutputField name="r" optype="continuous" dataType="double" feature="residual"/></Output>)";
  const auto residual_of = [](const std::string& document, const std::string& y) -> std::string {
    cpmml::Model model = load(document);
    const auto outputs = model.evaluate(cpmml::Input{{"x", "1"}, {"y", y}}).num_outputs();
    return outputs.count("r") ? std::to_string(outputs.at("r")) : std::string("N/A");
  };
  const std::string average = head + cat_y +
      R"(<MiningModel functionName="classification"><MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>)" +
      residual + R"(<Segmentation multipleModelMethod="average"><Segment><True/>)" + tree("classification", "1", "") +
      R"(</Segment><Segment><True/>)" + tree("classification", "2", "") + R"(</Segment></Segmentation></MiningModel></PMML>)";
  CHECK(residual_of(average, "1") == "N/A");
  CHECK(residual_of(average, "2") == "N/A");
  const std::string single = head + cat_y + tree("classification", "2", residual) + "</PMML>";
  CHECK(residual_of(single, "1") == "N/A");  // base: 1 - 2
  const std::string regression = head + R"(<DataField name="y" optype="continuous" dataType="double"/></DataDictionary>)" +
                                 tree("regression", "2", residual) + "</PMML>";
  CHECK(residual_of(regression, "5") == std::to_string(3.0));
}

static void regression_normalizations() {
  const auto reg = [](const std::string& method) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary><DataField name="x" optype="continuous" dataType="double"/><DataField name="y" optype="continuous" dataType="double"/></DataDictionary>
  <RegressionModel functionName="regression" normalizationMethod=")" +
           method + R"("><MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>
  <RegressionTable intercept="0"><NumericPredictor name="x" coefficient="1"/></RegressionTable></RegressionModel></PMML>)";
  };
  const auto cls = [](const std::string& method, const std::string& optype) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary><DataField name="x" optype="continuous" dataType="double"/><DataField name="y" optype=")" +
           optype + R"(" dataType="string"><Value value="a"/><Value value="b"/><Value value="c"/></DataField></DataDictionary>
  <RegressionModel functionName="classification" normalizationMethod=")" +
           method + R"("><MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>
  <Output><OutputField name="p_c" feature="probability" value="c" dataType="double"/></Output>
  <RegressionTable targetCategory="a" intercept="0"><NumericPredictor name="x" coefficient="1"/></RegressionTable>
  <RegressionTable targetCategory="b" intercept="1"/><RegressionTable targetCategory="c" intercept="0"/></RegressionModel></PMML>)";
  };
  for (const char* method : {"none", "softmax", "logit", "probit", "cloglog", "exp", "loglog", "cauchit"})
    CHECK(load_error(reg(method)).empty());
  CHECK(contains(load_error(reg("simplemax")), "normalizationMethod=\"simplemax\" does not apply to functionName=\"regression\""));
  for (const char* optype : {"categorical", "ordinal"}) {
    for (const char* method : {"none", "simplemax", "softmax"}) CHECK(load_error(cls(method, optype)).empty());
    // P6.56, decision (23a): a link method on a categorical target with
    // three tables is "classification other any ERROR" (approved_load_errors).
    for (const char* method : {"logit", "probit", "cloglog", "loglog", "cauchit"})
      CHECK(load_error(cls(method, optype)).empty() == (std::string_view(optype) == "ordinal"));
    CHECK(contains(load_error(cls("exp", optype)), "normalizationMethod=\"exp\" does not apply to functionName=\"classification\""));
  }
  const auto predicts = [](const std::string& document, const std::string& x) {
    cpmml::Model model = load(document);
    const auto result = model.evaluate(cpmml::Input{{"x", x}});
    return result.empty() ? std::string("N/A") : result.as_string();
  };
  // y = (x, 1, 0): simplemax p = y / (x + 1).
  CHECK(predicts(cls("simplemax", "categorical"), "2") == "a");   // 2/3, 1/3, 0
  CHECK(predicts(cls("simplemax", "categorical"), "-0.5") == "b");  // -1, 2, 0 (sum 0.5)
  CHECK(predicts(cls("simplemax", "categorical"), "-3") == "a");  // 1.5, -0.5, 0 (sum -2)
  CHECK(predicts(cls("simplemax", "categorical"), "-1") == "N/A");  // sum 0: undefined
  CHECK(predicts(cls("simplemax", "categorical"), "INF") == "N/A");  // inf / inf: undefined
  CHECK(predicts(cls("simplemax", "ordinal"), "-1") == "N/A");
  // 0 / -2 is the probability 0, one zero (XML Schema Part 2 §3.2.5), not -0.
  {
    cpmml::Model model = load(cls("simplemax", "categorical"));
    const auto outputs = model.evaluate(cpmml::Input{{"x", "-3"}}).num_outputs();
    CHECK(outputs.count("p_c") == 1 && outputs.at("p_c") == 0 && !std::signbit(outputs.at("p_c")));
  }
  // The same through a segment's predicted value (Segment::predict, the path
  // selectAll reads): no prediction is written null.
  {
    std::string segment = cls("simplemax", "categorical");
    segment = segment.substr(segment.find("<RegressionModel"));
    segment = segment.substr(0, segment.find("</PMML>"));
    const std::string mining = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary><DataField name="x" optype="continuous" dataType="double"/><DataField name="y" optype="categorical" dataType="string"><Value value="a"/><Value value="b"/><Value value="c"/></DataField></DataDictionary>
  <MiningModel functionName="classification"><MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>
  <Segmentation multipleModelMethod="selectAll"><Segment><True/>)" + segment + R"(</Segment></Segmentation></MiningModel></PMML>)";
    CHECK(predicts(mining, "2") == "[a]");
    CHECK(predicts(mining, "-1") == "[null]");
  }
  // exp: exp(y), +INF past the double range; loglog: exp(-exp(-y)), so
  // 0.69220062755534635 at y = 1 and 0.06598803584531254 at y = -1 (the mirror
  // image exp(-exp(y)) swaps them), to within a few ulp (libm's exp).
  const auto near = [](const std::string& text, double expected) {
    const double v = std::stod(text);
    return std::abs(v - expected) <= 1e-15 * std::abs(expected);
  };
  CHECK(near(predicts(reg("exp"), "1"), 2.718281828459045));
  CHECK(predicts(reg("exp"), "710") == "Infinity");
  CHECK(near(predicts(reg("loglog"), "1"), 0.69220062755534635));
  CHECK(near(predicts(reg("loglog"), "-1"), 0.06598803584531254));
}

// Design item P6.46 (B118, B117, B114; D95, D91): a NeuralNetwork predicts
// every target MiningField, each from the NeuralOutputs that decode it
// (bind::neural_output_target; NeuralNetwork.html: "the computed activation
// of the output neurons is compared with the normalized values of the
// corresponding target fields"); the first is the model's (P6.42), the
// others Result::target(name)'s and their OutputFields' (P6.48). A target
// after the first whose decoding would fail a load check the document never
// met before is not predicted, and the document loads (W-NEURAL-TARGET-
// UNEXPOSED). A layer's simplemax p_j = y_j / Sum(y_i) is undefined over a
// sum of 0 or one that is not finite: no prediction (D91). Fixtures
// fix_nn_two_targets_* and fix_nn_simplemax*.
static void neural_network_targets() {
  // y1 {a, b} from neurons 1, 2 (x, 1); y2 from neurons 3, 4 (-x, 0.5).
  const auto two = [](const std::string& y2_values, const std::string& outputs, const std::string& output_fields,
                      const std::string& y1_field = R"(<DataField name="y1" optype="categorical" dataType="string"><Value value="a"/><Value value="b"/></DataField>)") {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary><DataField name="x" optype="continuous" dataType="double"/>
  )" + y1_field + R"(
  <DataField name="y2" optype="categorical" dataType="string">)" +
           y2_values + R"(</DataField></DataDictionary>
  <NeuralNetwork functionName="classification" activationFunction="identity">
  <MiningSchema><MiningField name="x"/><MiningField name="y1" usageType="target"/><MiningField name="y2" usageType="target"/></MiningSchema>
  <Output>)" + output_fields +
           R"(</Output>
  <NeuralInputs><NeuralInput id="0"><DerivedField optype="continuous" dataType="double"><FieldRef field="x"/></DerivedField></NeuralInput></NeuralInputs>
  <NeuralLayer><Neuron id="1" bias="0"><Con from="0" weight="1"/></Neuron><Neuron id="2" bias="1"><Con from="0" weight="0"/></Neuron>
  <Neuron id="3" bias="0"><Con from="0" weight="-1"/></Neuron><Neuron id="4" bias="0.5"><Con from="0" weight="0"/></Neuron></NeuralLayer>
  <NeuralOutputs>)" + outputs +
           R"(</NeuralOutputs></NeuralNetwork></PMML>)";
  };
  const auto nd = [](const char* neuron, const char* field, const char* value) {
    return std::string(R"(<NeuralOutput outputNeuron=")") + neuron +
           R"("><DerivedField optype="categorical" dataType="string"><NormDiscrete field=")" + field + R"(" value=")" +
           value + R"("/></DerivedField></NeuralOutput>)";
  };
  const std::string ab = R"(<Value value="a"/><Value value="b"/>)";
  const std::string y1 = nd("1", "y1", "a") + nd("2", "y1", "b");
  const std::string y2 = nd("3", "y2", "a") + nd("4", "y2", "b");
  // An OutputField without targetField in a multi-target model (Output.html:
  // "targetField is a required attribute in case the model has multiple
  // target fields"; JPMML 1.7.7 refuses it): the model's target's, y1. One
  // with targetField="y2" is y2's, its residual against y2's actual value
  // (JPMML 1.7.7: P(y2 = a) 1.0, residual -1.0 for y2 = b at x = -1).
  const std::string untargeted = R"(<OutputField name="pv" feature="predictedValue" dataType="string"/>)"
                                 R"(<OutputField name="pa" feature="probability" value="a" dataType="double"/>)"
                                 R"(<OutputField name="pa2" feature="probability" value="a" targetField="y2" dataType="double"/>)"
                                 R"(<OutputField name="r2" feature="residual" targetField="y2" dataType="double"/>)";
  {
    cpmml::Model model = load(two(ab, y2 + y1, untargeted));
    const auto result = model.evaluate(cpmml::Input{{"x", "-1"}, {"y2", "b"}});  // y1 (-1, 1): b; y2 (1, 0.5): a
    CHECK(result.as_string() == "b");
    CHECK(result.str_outputs().count("pv") && result.str_outputs().at("pv") == "b");
    CHECK(result.num_outputs().count("pa") && result.num_outputs().at("pa") == -1.0);
    CHECK(result.num_outputs().count("pa2") && result.num_outputs().at("pa2") == 1.0);
    CHECK(result.num_outputs().count("r2") && result.num_outputs().at("r2") == -1.0);
    CHECK(result.target("y2").as_string() == "a");
    // y2's actual value goes through its MiningField: invalid, the record fails
    // (JPMML 1.7.7: ValueCheckException); absent, no residual (D58).
    CHECK(throws<cpmml::InvalidValueException>([&] { model.evaluate(cpmml::Input{{"x", "-1"}, {"y2", "zz"}}); }));
    CHECK(!model.evaluate(cpmml::Input{{"x", "-1"}}).num_outputs().count("r2"));
  }
  // y2's classes c, d no longer join y1's: P(c) is 0 in y1's distribution, and
  // y2 predicts c.
  {
    cpmml::Model model = load(two(R"(<Value value="c"/><Value value="d"/>)", y1 + nd("3", "y2", "c") + nd("4", "y2", "d"),
                                  R"(<OutputField name="pc" feature="probability" value="c" dataType="double"/>)"));
    const auto result = model.evaluate(cpmml::Input{{"x", "-1"}});  // c (1.0) would win across both
    CHECK(result.as_string() == "b");
    CHECK(result.num_outputs().count("pc") && result.num_outputs().at("pc") == 0.0);
    CHECK(result.target("y2").as_string() == "c");
  }
  // No output decodes y1 and no Target of it states priors: no prediction
  // (W-NEURAL-TARGET-NO-OUTPUT, decision (20)), also
  // through a segment's predicted value (predict_raw); y2 is predicted.
  {
    const std::string only_y2 = two(ab, y2, "");
    cpmml::Model model = load(only_y2);
    const auto result = model.evaluate(cpmml::Input{{"x", "2"}});
    CHECK(result.empty());
    CHECK(result.target("y2").as_string() == "b");
  }
  // y2 a double target: its classes are written as its dataType writes them,
  // "2.0" (InternalModel::present, D83; JPMML 1.7.7: 2.0), and an OutputField
  // of y2 reads the class by value.
  {
    std::string doubles = two("", y1 + nd("3", "y2", "1") + nd("4", "y2", "2"),
                              R"(<OutputField name="p21" feature="probability" value="1.0" targetField="y2" dataType="double"/>)");
    doubles.replace(doubles.find(R"(<DataField name="y2" optype="categorical" dataType="string">)"),
                    std::string(R"(<DataField name="y2" optype="categorical" dataType="string">)").size(),
                    R"(<DataField name="y2" optype="categorical" dataType="double"><Value value="1"/><Value value="2"/>)");
    cpmml::Model model = load(doubles);
    const auto result = model.evaluate(cpmml::Input{{"x", "2"}});  // y2 (-2, 0.5): 2
    CHECK(result.target("y2").as_string() == "2.0");
    CHECK(result.num_outputs().count("p21") && result.num_outputs().at("p21") == -2.0);
  }
  // P6.28 per target: y1's "a" and y2's "a " are not one class (they were a
  // load error, the check comparing every output by y1).
  CHECK(load_error(two(ab, y1 + nd("3", "y2", "a ") + nd("4", "y2", "b"), "")).empty());
  // y2's "a " is read by y2, whose Values have no "a ": the class a, though
  // y1 declares a Value "a " (read by y1 it kept its blank, no class of y2).
  {
    cpmml::Model model = load(two(ab, y1 + nd("3", "y2", "a ") + nd("4", "y2", "b"),
                                  R"(<OutputField name="pa2" feature="probability" value="a" targetField="y2" dataType="double"/>)",
                                  R"(<DataField name="y1" optype="categorical" dataType="string"><Value value="a "/><Value value="a"/><Value value="b"/></DataField>)"));
    const auto result = model.evaluate(cpmml::Input{{"x", "-1"}});
    CHECK(result.target("y2").as_string() == "a");
    CHECK(result.num_outputs().count("pa2") && result.num_outputs().at("pa2") == 1.0);
  }
  // Within y2, "a " and "a" are one class of y2 (P6.28): before P6.46 they
  // were read as classes of y1, which kept them apart (y1's Value "a ", or y1
  // an integer target), and the document loaded; it still loads, y2 is not
  // predicted (W-NEURAL-TARGET-UNEXPOSED), and its OutputFields have no
  // value (the P6.46 verification probes w/pr/p5.pmml and p6.pmml; JPMML
  // 1.7.7 keeps "a " and "a" as two classes of y2).
  {
    const std::string pa2 = R"(<OutputField name="pa2" feature="probability" value="a" targetField="y2" dataType="double"/>)";
    const std::string p5 = two(ab, nd("1", "y1", "a") + nd("2", "y1", "b") + nd("3", "y2", "a ") + nd("4", "y2", "a"), pa2,
                               R"(<DataField name="y1" optype="categorical" dataType="string"><Value value="a "/><Value value="a"/><Value value="b"/></DataField>)");
    const std::string p6 = two(ab, nd("1", "y1", "1") + nd("2", "y1", "2") + nd("3", "y2", "a ") + nd("4", "y2", "a"), pa2,
                               R"(<DataField name="y1" optype="categorical" dataType="integer"><Value value="1"/><Value value="2"/></DataField>)");
    for (const std::string* doc : {&p5, &p6}) {
      CHECK(load_error(*doc).empty());
      if (!load_error(*doc).empty()) continue;
      cpmml::Model model = load(*doc);
      const auto result = model.evaluate(cpmml::Input{{"x", "-1"}});
      CHECK(!result.empty() && result.target("y2").empty() && !result.num_outputs().count("pa2"));
    }
    CHECK(load(p5).evaluate(cpmml::Input{{"x", "2"}}).as_string() == "a");
    CHECK(load(p6).evaluate(cpmml::Input{{"x", "-1"}}).as_string() == "2");
  }
  // y2's Target with an attribute that is not of its XSD type: before P6.46
  // it was never built (W-TARGET-IGNORED) and the document loaded (JPMML
  // 1.7.7 loads it too); it still loads, y2 is not predicted
  // (W-NEURAL-TARGET-UNEXPOSED), y1 as base (the P6.46 verification probes
  // v/pr/t_badmin, t_badprior, t_badcast, t_badrescale). The model's own
  // target's malformed Target stays a load error, as on base.
  {
    const auto with_targets = [&](const std::string& targets) {
      std::string doc = two(ab, y1 + y2, R"(<OutputField name="pa2" feature="probability" value="a" targetField="y2" dataType="double"/>)");
      doc.replace(doc.find("<NeuralInputs>"), 0, "<Targets>" + targets + "</Targets>");
      return doc;
    };
    for (const char* bad : {R"(<Target field="y2" min="abc"/>)", R"(<Target field="y2" max="abc"/>)",
                            R"(<Target field="y2"><TargetValue value="a" priorProbability="abc"/></Target>)",
                            R"(<Target field="y2"><TargetValue value="a" defaultValue="abc"/></Target>)",
                            R"(<Target field="y2" castInteger="bogus"/>)", R"(<Target field="y2" rescaleFactor="zz"/>)",
                            R"(<Target field="y2" rescaleConstant="zz"/>)"}) {
      const std::string doc = with_targets(bad);
      CHECK(load_error(doc).empty());
      if (!load_error(doc).empty()) continue;
      cpmml::Model model = load(doc);
      const auto result = model.evaluate(cpmml::Input{{"x", "-1"}});
      CHECK(result.as_string() == "b" && result.target("y2").empty() && !result.num_outputs().count("pa2"));
    }
    CHECK(!load_error(with_targets(R"(<Target field="y1" min="abc"/>)")).empty());
    // A well-formed Target of y2 applies to y2 (displayValue).
    cpmml::Model shown = load(with_targets(
        R"(<Target field="y2"><TargetValue value="a" displayValue="A2"/><TargetValue value="b" displayValue="B2"/></Target>)"));
    CHECK(shown.evaluate(cpmml::Input{{"x", "-1"}}).target("y2").as_string() == "A2");
  }
  // A network without NeuralOutputs (pmml-4-4.xsd: minOccurs="0") has
  // nothing to decode: no prediction (it read past the end of its classes).
  {
    std::string none = two(ab, "", "");
    none.replace(none.find("<NeuralOutputs>"), std::string("<NeuralOutputs></NeuralOutputs>").size(), "");
    cpmml::Model model = load(none);
    const auto result = model.evaluate(cpmml::Input{{"x", "2"}});
    CHECK(result.empty() && result.target("y2").empty());
  }
  // Through a selectAll segment (Segment::predict, predict_raw): y1's class;
  // the segment's OutputField of y2 is y2's (selectFirst returns it).
  {
    std::string segment = two(ab, y2 + y1, R"(<OutputField name="s2" feature="predictedValue" targetField="y2" dataType="string"/>)");
    segment = segment.substr(segment.find("<NeuralNetwork"));
    segment = segment.substr(0, segment.find("</PMML>"));
    const auto mining = [&segment](const char* method) {
      return std::string(R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary><DataField name="x" optype="continuous" dataType="double"/>
  <DataField name="y1" optype="categorical" dataType="string"><Value value="a"/><Value value="b"/></DataField>
  <DataField name="y2" optype="categorical" dataType="string"><Value value="a"/><Value value="b"/></DataField></DataDictionary>
  <MiningModel functionName="classification"><MiningSchema><MiningField name="x"/><MiningField name="y1" usageType="target"/><MiningField name="y2" usageType="target"/></MiningSchema>
  <Segmentation multipleModelMethod=")") + method + R"("><Segment><True/>)" + segment + R"(</Segment></Segmentation></MiningModel></PMML>)";
    };
    cpmml::Model model = load(mining("selectAll"));
    CHECK(model.evaluate(cpmml::Input{{"x", "-1"}}).as_string() == "[b]");
    cpmml::Model first = load(mining("selectFirst"));
    const auto result = first.evaluate(cpmml::Input{{"x", "-1"}});
    CHECK(result.as_string() == "b");
    CHECK(result.str_outputs().count("s2") && result.str_outputs().at("s2") == "a");
  }

  // B114: simplemax, y = (x, s) with s the second neuron's bias.
  const auto simplemax = [](const std::string& bias, const std::string& activation) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary><DataField name="x" optype="continuous" dataType="double"/><DataField name="y" optype="categorical" dataType="string"><Value value="a"/><Value value="b"/></DataField></DataDictionary>
  <NeuralNetwork functionName="classification" activationFunction=")" +
           activation + R"("><MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>
  <Output><OutputField name="pa" feature="probability" value="a" dataType="double"/><OutputField name="pb" feature="probability" value="b" dataType="double"/></Output>
  <NeuralInputs><NeuralInput id="0"><DerivedField optype="continuous" dataType="double"><FieldRef field="x"/></DerivedField></NeuralInput></NeuralInputs>
  <NeuralLayer normalizationMethod="simplemax"><Neuron id="1" bias="0"><Con from="0" weight="1"/></Neuron><Neuron id="2" bias=")" +
           bias + R"("><Con from="0" weight="0"/></Neuron></NeuralLayer>
  <NeuralOutputs><NeuralOutput outputNeuron="1"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="y" value="a"/></DerivedField></NeuralOutput>
  <NeuralOutput outputNeuron="2"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="y" value="b"/></DerivedField></NeuralOutput></NeuralOutputs>
  </NeuralNetwork></PMML>)";
  };
  {
    cpmml::Model model = load(simplemax("-1", "identity"));
    // (0, -1) / -1: 0 / -1 is the probability 0, one zero (XML Schema Part 2
    // §3.2.5), not -0 (JPMML 1.7.7 writes 0.0).
    const auto outputs = model.evaluate(cpmml::Input{{"x", "0"}}).num_outputs();
    CHECK(outputs.count("pa") && outputs.at("pa") == 0 && !std::signbit(outputs.at("pa")));
    CHECK(outputs.count("pb") && outputs.at("pb") == 1.0);
    // (-2, -1) / -3: the formula, a: 2/3 (it kept the raw activations: b).
    CHECK(model.evaluate(cpmml::Input{{"x", "-2"}}).as_string() == "a");
    CHECK(model.evaluate(cpmml::Input{{"x", "1"}}).empty());  // sum 0
    CHECK(model.evaluate(cpmml::Input{{"x", "INF"}}).empty());  // inf / inf
    CHECK(model.evaluate(cpmml::Input{{"x", "NaN"}}).empty());  // sum NaN
  }
  // Through a selectAll segment (predict_raw): no prediction is null.
  {
    std::string segment = simplemax("1", "identity");
    segment = segment.substr(segment.find("<NeuralNetwork"));
    segment = segment.substr(0, segment.find("</PMML>"));
    const std::string mining = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary><DataField name="x" optype="continuous" dataType="double"/><DataField name="y" optype="categorical" dataType="string"><Value value="a"/><Value value="b"/></DataField></DataDictionary>
  <MiningModel functionName="classification"><MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>
  <Segmentation multipleModelMethod="selectAll"><Segment><True/>)" + segment + R"(</Segment></Segmentation></MiningModel></PMML>)";
    cpmml::Model model = load(mining);
    CHECK(model.evaluate(cpmml::Input{{"x", "-3"}}).as_string() == "[a]");  // 1.5, -0.5
    CHECK(model.evaluate(cpmml::Input{{"x", "-1"}}).as_string() == "[null]");
  }
  // softmax is shifted by the largest activation: y = (1000, 1) is 1.0, 0.0,
  // not inf / inf (JPMML 1.7.7 alike).
  {
    std::string softmax = simplemax("1", "identity");
    softmax.replace(softmax.find("simplemax"), 9, "softmax");
    cpmml::Model model = load(softmax);
    const auto outputs = model.evaluate(cpmml::Input{{"x", "1000"}}).num_outputs();
    CHECK(outputs.count("pa") && outputs.at("pa") == 1.0 && outputs.at("pb") == 0.0);
  }
  // A simplemax quotient keeps its IEEE sign outside a classification
  // network's output layer (D83, decision (12u)): a regression network's
  // (0, -2) / -2 predicts -0.0, as JPMML 1.7.7 (it was written +0).
  {
    const std::string regression = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary><DataField name="x" optype="continuous" dataType="double"/><DataField name="y" optype="continuous" dataType="double"/></DataDictionary>
  <NeuralNetwork functionName="regression" activationFunction="identity"><MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>
  <Output><OutputField name="py" feature="predictedValue" dataType="double"/></Output>
  <NeuralInputs><NeuralInput id="0"><DerivedField optype="continuous" dataType="double"><FieldRef field="x"/></DerivedField></NeuralInput></NeuralInputs>
  <NeuralLayer normalizationMethod="simplemax"><Neuron id="1" bias="0"><Con from="0" weight="1"/></Neuron><Neuron id="2" bias="-2"><Con from="0" weight="0"/></Neuron></NeuralLayer>
  <NeuralOutputs><NeuralOutput outputNeuron="1"><DerivedField optype="continuous" dataType="double"><FieldRef field="y"/></DerivedField></NeuralOutput></NeuralOutputs>
  </NeuralNetwork></PMML>)";
    cpmml::Model model = load(regression);
    const auto outputs = model.evaluate(cpmml::Input{{"x", "0"}}).num_outputs();
    CHECK(outputs.count("py") && outputs.at("py") == 0 && std::signbit(outputs.at("py")));
    CHECK(model.evaluate(cpmml::Input{{"x", "0"}}).as_string() == "-0.0");
    CHECK(model.evaluate(cpmml::Input{{"x", "1"}}).as_string() == "-1.0");
  }
}

// Design item P6.51 (B123, B124, B125; decision (14w), (21)): entries listed
// twice. Probes p6s/p6_51_duplicate_entries/probe (as: items as field names;
// ts: a basket, JPMML 1.7.7 through java/Basket.java; tx; rg). An Item or
// Itemset id twice replaced the first element silently (base: item_dup
// scored c at a = 0, b = 1 by the second Item, none at a = 1); JPMML refuses
// both ("Element Item is not valid"). The references, rule ids and Item
// values the spec constrains without a merge keep loading (bind_report's
// W- rule cases); a TextDictionary term twice is two columns (B124).
static void duplicate_entries() {
  const auto association = [](const std::string& items, const std::string& itemsets, const std::string& rules,
                              bool basket) {
    const std::string dd = basket ? R"(<DataField name="tid" optype="categorical" dataType="string"/>
<DataField name="item" optype="categorical" dataType="string"/>)"
                                  : R"(<DataField name="a" optype="continuous" dataType="integer"/>
<DataField name="b" optype="continuous" dataType="integer"/>
<DataField name="c" optype="continuous" dataType="integer"/>)";
    const std::string mining = basket ? R"(<MiningField name="tid" usageType="group"/><MiningField name="item"/>)"
                                      : R"(<MiningField name="a"/><MiningField name="b"/><MiningField name="c"/>)";
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML version="4.4" xmlns="http://www.dmg.org/PMML-4_4"><Header/>
<DataDictionary>)" +
           dd + R"(</DataDictionary>
<AssociationModel functionName="associationRules" numberOfTransactions="10" minimumSupport="0.1" minimumConfidence="0.1" numberOfItems="3" numberOfItemsets="3" numberOfRules="2">
<MiningSchema>)" +
           mining + R"(</MiningSchema>
<Output><OutputField name="rid" feature="entityId" rank="1" dataType="string" optype="categorical" algorithm="recommendation"/></Output>
)" + items +
           itemsets + rules + "</AssociationModel></PMML>";
  };
  const std::string items = R"(<Item id="1" value="a"/><Item id="2" value="b"/><Item id="3" value="c"/>)";
  const std::string itemsets =
      R"(<Itemset id="A"><ItemRef itemRef="1"/></Itemset><Itemset id="B"><ItemRef itemRef="2"/></Itemset><Itemset id="C"><ItemRef itemRef="3"/></Itemset>)";
  const std::string r1 = R"(<AssociationRule id="R1" antecedent="A" consequent="C" support="0.5" confidence="0.5"/>)";
  const std::string r2 = R"(<AssociationRule id="R2" antecedent="B" consequent="C" support="0.5" confidence="0.6"/>)";
  const auto error_is = [](const std::string& error, const std::string& what) {
    return contains(error, "E-KEY-DUPLICATE: AssociationModel: " + what) &&
           contains(error, "one element per id: P6.51, B123");
  };
  for (const bool basket : {false, true}) {
    // item_dup: the Items 1 and 2 of id "1" (and an Item "2" for the
    // Itemset B, whose unknown reference is a load error since P6.56).
    CHECK(error_is(
        load_error(association(
            R"(<Item id="1" value="a"/><Item id="1" value="b"/><Item id="2" value="d"/><Item id="3" value="c"/>)",
            itemsets, r1, basket)),
        "Items 1 and 2 name id \"1\" twice (AssociationRules.html: \"Obviously the id of an Item must be "
        "unique\""));
    CHECK(error_is(load_error(association(items + R"(<Item id="2" value="d"/>)", itemsets, r1, basket)),
                   "Items 2 and 4 name id \"2\" twice"));
    // itemset_dup.
    CHECK(error_is(
        load_error(association(
            items,
            R"(<Itemset id="A"><ItemRef itemRef="1"/></Itemset><Itemset id="A"><ItemRef itemRef="2"/></Itemset><Itemset id="C"><ItemRef itemRef="3"/></Itemset>)",
            r1, basket)),
        "Itemsets 1 and 2 name id \"A\" twice (AssociationRules.html: Itemset@id \"An identification to "
        "uniquely identify an Itemset\""));
    CHECK(error_is(load_error(association(items, itemsets + R"(<Itemset id="B"/>)", r1, basket)),
                   "Itemsets 2 and 4 name id \"B\" twice"));
    // An Item id equal to an Itemset id, ids that differ only by blanks or
    // case: distinct ids (xs:string, each in its own set of elements).
    CHECK(loads(association(
        R"(<Item id="A" value="a"/><Item id="A " value="b"/><Item id="a" value="c"/>)",
        R"(<Itemset id="A"><ItemRef itemRef="A"/></Itemset><Itemset id="C"><ItemRef itemRef="a"/></Itemset>)", r1,
        basket)));
    // Loads as before: one ItemRef twice in an Itemset (a set; P6.40's
    // rule for set members), two Items of one value (W- rule case in
    // bind_report). An unknown ItemRef and two rules of one id are load
    // errors since P6.56 (approved_load_errors).
    CHECK(loads(association(
        items,
        R"(<Itemset id="A"><ItemRef itemRef="1"/><ItemRef itemRef="1"/></Itemset><Itemset id="C"><ItemRef itemRef="3"/></Itemset>)",
        r1, basket)));
    CHECK(loads(association(R"(<Item id="1" value="a"/><Item id="2" value="a"/><Item id="3" value="c"/>)", itemsets,
                            r1 + r2, basket)));
  }

  // TextModel (B124): terms good, bad, good; documents A (column 1), B
  // (column 3), C (columns 1 and 3). "good" is both columns 1 and 3 (Text.html
  // index mapping): C (base: column 3 only, B).
  const auto text_model = [](const std::string& terms) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML version="4.4" xmlns="http://www.dmg.org/PMML-4_4"><Header/>
<DataDictionary><DataField name="review" optype="categorical" dataType="string"/>
<DataField name="label" optype="categorical" dataType="string"><Value value="A"/><Value value="B"/><Value value="C"/></DataField></DataDictionary>
<TextModel functionName="classification" numberOfTerms="3" numberOfDocuments="3">
<MiningSchema><MiningField name="review"/><MiningField name="label" usageType="predicted"/></MiningSchema>
<TextDictionary><Array n="3" type="string">)" +
           terms + R"(</Array></TextDictionary>
<TextCorpus><TextDocument id="1"/><TextDocument id="2"/><TextDocument id="3"/></TextCorpus>
<DocumentTermMatrix><Matrix nbRows="3" nbCols="3"><MatCell row="1" col="1">1.0</MatCell><MatCell row="2" col="3">1.0</MatCell><MatCell row="3" col="1">1.0</MatCell><MatCell row="3" col="3">1.0</MatCell></Matrix></DocumentTermMatrix>
<TextModelNormalization localTermWeights="termFrequency" documentNormalization="cosine"/>
<TextModelSimiliarity similarityType="cosine"/>
<ClassLabels><Array n="3" type="string">A B C</Array></ClassLabels>
</TextModel></PMML>)";
  };
  {
    cpmml::Model twice = load(text_model("good bad good"));
    CHECK(twice.evaluate({{"review", "good"}}).as_string() == "C");
    // Every term once: unchanged.
    cpmml::Model once = load(text_model("good bad fine"));
    CHECK(once.evaluate({{"review", "good"}}).as_string() == "A");
    CHECK(once.evaluate({{"review", "fine"}}).as_string() == "B");
  }
}

// Design item P6.56, decision (23a) (decided 2026-11-28 after the P6.50/P6.53
// redos): four documents the spec forbids, which loaded with a report-mode
// warning (P6.50, P6.51, P6.54), are load errors. Probes
// p6u/p6_56_approved_load_errors/probe (JPMML 1.7.7 through java/Fields.java).
// The line `line_of(document, needle)` is the 1-based line of the first
// `needle` in the document, as the binder's errors give it.
static std::size_t line_of(const std::string& document, const std::string& needle) {
  const std::size_t at = document.find(needle);
  if (at == std::string::npos) throw std::logic_error("line_of: \"" + needle + "\" not found");
  return 1 + static_cast<std::size_t>(std::count(document.begin(), document.begin() + at, '\n'));
}

// The document's prediction at x, "N/A" for none, "LOAD-ERROR: ..." when it
// does not load.
static std::string at_x(const std::string& document, const std::string& x) {
  try {
    const cpmml::Model model = load(document);
    const auto result = model.evaluate(cpmml::Input{{"x", x}});
    return result.empty() ? std::string("N/A") : result.as_string();
  } catch (const cpmml::ParsingException& e) {
    return std::string("LOAD-ERROR: ") + e.what();
  }
}

// Design item P6.63 (decision (28a), B141): one text, one reading. A
// document category text with trailing blanks that one table writes twice
// identically is read the same both times (lexical::without_trailing_blanks_distinct,
// the MapValues guard in expression/mapvalues.h), so the table meets it as
// it meets the same text written without blanks: a MapValues, a field's
// CategoricalPredictors and a BayesInput's PairCounts refuse it
// (E-KEY-DUPLICATE, the binder's report's message: test/bind_report.cc
// p6.63-*); a DataField's Values read it as one Value written twice. Before
// P6.63 the guard kept the second text as written, which no input equals
// (the input has no trailing blank): the document loaded with one entry
// silently unreachable. Distinct texts ("a" beside "a ", "a " beside "a\t")
// keep the P6.6b guard (rule (4)): the later one keeps its text.
static void blank_text_twice() {
  const std::string mv_basis =
      " (Transformations.html: \"it is an error if the table entries used for matching are not unique\"; one row "
      "per key once typed: B42)";
  CHECK(load_error(typed_doc(map_values("double", "s", {{"a ", "1"}, {"a ", "2"}}))) ==
        "E-KEY-DUPLICATE: MapValues: InlineTable rows 1 and 2 name key <k>a </k> twice" + mv_basis);
  CHECK(load_error(typed_doc(map_values("double", "s", {{"a ", "1"}, {"b", "5"}, {"a ", "2"}}))) ==
        "E-KEY-DUPLICATE: MapValues: InlineTable rows 1 and 3 name key <k>a </k> twice" + mv_basis);
  // "a\t" between the two keeps its text (distinct, the guard's), the third
  // row is the first one's text again.
  CHECK(load_error(typed_doc(map_values("double", "s", {{"a ", "1"}, {"a\t", "5"}, {"a ", "2"}}))) ==
        "E-KEY-DUPLICATE: MapValues: InlineTable rows 1 and 3 name key <k>a </k> twice" + mv_basis);
  // "a" written as such: the "a " rows keep their text (P6.6b), and they are
  // one text twice, as before P6.63.
  CHECK(load_error(typed_doc(map_values("double", "s", {{"a ", "1"}, {"a", "5"}, {"a ", "2"}}))) ==
        "E-KEY-DUPLICATE: MapValues: InlineTable rows 1 and 3 name key <k>a </k> twice" + mv_basis);
  CHECK(loads(typed_doc(map_values("double", "s", {{"a", "1"}, {"a ", "2"}}))));
  CHECK(loads(typed_doc(map_values("double", "s", {{"a ", "1"}, {"a\t", "2"}}))));
  CHECK(loads(typed_doc(map_values("double", "s", {{"a ", "1"}, {"b ", "2"}}))));
  {
    // Two columns: the integer cells 3 and 3.0 are one value (§3.4 K1), so
    // the rows are one key twice, as the report reads them.
    const std::string two = R"(<DerivedField name="x" optype="continuous" dataType="double"><MapValues outputColumn="v"><FieldColumnPair field="s" column="k"/><FieldColumnPair field="i" column="n"/><InlineTable><row><k>a </k><n>3</n><v>1</v></row><row><k>a </k><n>3.0</n><v>2</v></row></InlineTable></MapValues></DerivedField>)";
    CHECK(load_error(typed_doc(two)) ==
          "E-KEY-DUPLICATE: MapValues: InlineTable rows 1 and 2 name key <k>a </k> <n>3</n> twice (written <k>a "
          "</k> <n>3</n> and <k>a </k> <n>3.0</n>)" + mv_basis);
  }
  // A CategoricalPredictor value of s written "a " twice.
  const auto cps = [](const std::string& first, const std::string& second) {
    return typed_doc("", R"(<CategoricalPredictor name="s" value=")" + first +
                             R"(" coefficient="1"/><CategoricalPredictor name="s" value=")" + second +
                             R"(" coefficient="2"/>)");
  };
  CHECK(load_error(cps("a ", "a ")) ==
        "E-KEY-DUPLICATE: RegressionModel: RegressionTable 1 CategoricalPredictors 1 and 2 of field \"s\" name value "
        "\"a \" twice (Regression.html: \"it must not have multiple CategoricalPredictors with the same pair of name "
        "and value\"; one entry per value: P6.40, D88)");
  CHECK(loads(cps("a", "a ")));
  CHECK(loads(cps("a ", "b ")));
  // A PairCounts value of s written "p " twice, also after an inline
  // categorical string DerivedField (decided 2026-11-21, (h)).
  const auto nb = [](const std::string& first, const std::string& second, bool derived) {
    const std::string tv =
        R"(<TargetValueCounts><TargetValueCount value="y1" count="2"/><TargetValueCount value="y2" count="3"/></TargetValueCounts>)";
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary><DataField name="s" optype="categorical" dataType="string"/>
    <DataField name="y" optype="categorical" dataType="string"><Value value="y1"/><Value value="y2"/></DataField></DataDictionary>
  <NaiveBayesModel functionName="classification" threshold="0.001">
    <MiningSchema><MiningField name="s"/><MiningField name="y" usageType="target"/></MiningSchema>
    <BayesInputs><BayesInput fieldName="s">)" +
           std::string(derived ? R"(<DerivedField name="sd" optype="categorical" dataType="string"><FieldRef field="s"/></DerivedField>)"
                               : "") +
           R"(<PairCounts value=")" + first + R"(">)" + tv + R"(</PairCounts><PairCounts value=")" + second + R"(">)" + tv +
           R"(</PairCounts></BayesInput></BayesInputs>
    <BayesOutput fieldName="y"><TargetValueCounts><TargetValueCount value="y1" count="4"/><TargetValueCount value="y2" count="6"/></TargetValueCounts></BayesOutput>
  </NaiveBayesModel>
</PMML>)";
  };
  const std::string pc_twice =
      "E-KEY-DUPLICATE: NaiveBayesModel: BayesInput \"s\" has two PairCounts for value \"p\" (NaiveBayes.html: \"for "
      "each value Iij of that field, an element PairCounts lists, for each value Tk of the target field, the number "
      "of occurrences of that predictor value jointly with that target value\", one PairCounts per value; P6.34, "
      "D82)";
  CHECK(load_error(nb("p ", "p ", false)) == pc_twice);
  CHECK(load_error(nb("p ", "p ", true)) == pc_twice);
  CHECK(loads(nb("p", "p ", false)));
  CHECK(loads(nb("p", "p ", true)));
  // A DataField's Values: "a " valid and "a " invalid (or missing) are read
  // as "a" and "a", as the same document written without the blanks reads
  // them: one value under two properties, which P6.64 (decision (29a))
  // makes a load error (before P6.64 an input "a" was invalid, or missing;
  // before P6.63 the second Value kept "a ", which no input equals, so "a"
  // was valid). The same Value twice is one Value, as before.
  const auto values = [](const std::string& values_xml) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary><DataField name="s" optype="categorical" dataType="string">)" +
           values_xml + R"(</DataField><DataField name="y" optype="continuous" dataType="double"/></DataDictionary>
  <RegressionModel functionName="regression">
    <MiningSchema><MiningField name="s" invalidValueTreatment="returnInvalid"/><MiningField name="y" usageType="target"/></MiningSchema>
    <RegressionTable intercept="1"><CategoricalPredictor name="s" value="a" coefficient="10"/></RegressionTable>
  </RegressionModel>
</PMML>)";
  };
  const auto score = [](const cpmml::Model& model, const std::string& s) {
    cpmml::Input input;
    input["s"] = s;
    try {
      return model.evaluate(input).as_string();
    } catch (const cpmml::InvalidValueException&) {
      return std::string("INVALID");
    }
  };
  const std::string property_basis =
      " (DataDictionary.html: \"Mining models distinguish three properties of values\", \"Valid value: A value "
      "which is neither missing nor invalid\"; one property per value: P6.64, decision (29a))";
  for (const std::string blank : {"", " "}) {
    const cpmml::Model twice = load(values(R"(<Value value="a)" + blank + R"("/><Value value="b"/><Value value="a)" +
                                           blank + R"("/>)"));
    CHECK(score(twice, "a") == "11.0" && score(twice, "a ") == "11.0" && score(twice, "b") == "1.0");
    CHECK(load_error(values(R"(<Value value="a)" + blank + R"("/><Value value="b"/><Value value="a)" + blank +
                            R"(" property="invalid"/>)")) ==
          "E-KEY-DUPLICATE: DataField \"s\": Values 1 and 3 name value \"a" + blank +
              "\" twice, as valid and as invalid" + property_basis);
    CHECK(load_error(values(R"(<Value value="a)" + blank + R"("/><Value value="b"/><Value value="a)" + blank +
                            R"(" property="missing"/>)")) ==
          "E-KEY-DUPLICATE: DataField \"s\": Values 1 and 3 name value \"a" + blank +
              "\" twice, as valid and as missing" + property_basis);
  }
  {
    // Distinct texts: "a" valid and "a " invalid keep the guard ("a " kept).
    const cpmml::Model distinct =
        load(values(R"(<Value value="a"/><Value value="b"/><Value value="a " property="invalid"/>)"));
    CHECK(score(distinct, "a") == "11.0" && score(distinct, "a ") == "11.0");
  }
}

// Design item P6.63 (decision (28b)): E-KEY-NAN has one rule and one message
// per site, the binder's report's too (bind::is_nan_key_text,
// mapvalues_nan_key_message, simple_set_nan_member_message; test/bind_report.cc
// p6.63-nan-*): the row's position and its cell as written; the member's
// position and text.
static void nan_key_messages() {
  const std::string basis = ", which matches no input (§2.7, D26: a NaN key is a load error)";
  CHECK(load_error(typed_doc(map_values("double", "d", {{"1", "1"}, {"NaN", "2"}}))) ==
        "E-KEY-NAN: MapValues: InlineTable row 2 has the key cell <k>NaN</k>, a NaN" + basis);
  CHECK(load_error(typed_doc(map_values("double", "i", {{"NaN", "1"}}))) ==
        "E-KEY-NAN: MapValues: InlineTable row 1 has the key cell <k>NaN</k>, a NaN" + basis);
  CHECK(load_error(typed_doc(map_values("double", "f", {{"1", "1"}, {"3", "2"}, {" NaN ", "2"}}))) ==
        "E-KEY-NAN: MapValues: InlineTable row 3 has the key cell <k> NaN </k>, a NaN" + basis);
  CHECK(load_error(set_tree("d", "1 NaN 3")) ==
        "E-KEY-NAN: SimpleSetPredicate field=\"d\": Array member 2 \"NaN\" is NaN" + basis);
  CHECK(load_error(set_tree("d", "NaN 2 NaN")) ==
        "E-KEY-NAN: SimpleSetPredicate field=\"d\": Array member 1 \"NaN\" is NaN" + basis);
}

static void approved_load_errors() {
  // (1) MultipleModels.html: "For the first seven combination methods the
  // models in all segments must have the same target variable"; sum and
  // weightedSum, "The first six methods are applied to the predicted values
  // of all models for which the predicate evaluates to true". JPMML 1.7.7
  // scores the y-target documents below (average of 3.0 and 12.0 at x = 2:
  // 7.5) and refuses the y,z ones ("Expected 1 target field, got 2 target
  // fields"); D107.
  const auto seg = [](const std::string& target, const std::string& intercept = "0") {
    return R"(<Segment><True/><RegressionModel functionName="regression"><MiningSchema><MiningField name="x"/>)" +
           (target.empty() ? std::string() : R"(<MiningField name=")" + target + R"(" usageType="target"/>)") +
           R"(</MiningSchema><RegressionTable intercept=")" + intercept +
           R"("><NumericPredictor name="x" coefficient="1"/></RegressionTable></RegressionModel></Segment>)" + "\n";
  };
  const std::string y =
      R"(<MiningField name="y" usageType="target"/><MiningField name="z" usageType="supplementary"/>)";
  const std::string y_z = R"(<MiningField name="y" usageType="target"/><MiningField name="z" usageType="target"/>)";
  const auto mining = [](const std::string& method, const std::string& targets, const std::string& segments) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
<DataDictionary><DataField name="x" optype="continuous" dataType="double"/><DataField name="y" optype="continuous" dataType="double"/><DataField name="z" optype="continuous" dataType="double"/></DataDictionary>
<MiningModel functionName="regression"><MiningSchema><MiningField name="x"/>)" +
           targets + R"(</MiningSchema>
<Segmentation multipleModelMethod=")" +
           method + "\">\n" + segments + "</Segmentation></MiningModel></PMML>";
  };
  const auto nested = [](const std::string& method, const std::string& targets, const std::string& segments) {
    return R"(<Segment><True/><MiningModel functionName="regression"><MiningSchema><MiningField name="x"/>)" + targets +
           R"(</MiningSchema><Segmentation multipleModelMethod=")" + method + "\">\n" + segments +
           "</Segmentation></MiningModel></Segment>\n";
  };
  const auto segments_differ = [](const std::string& error, const std::string& method) {
    return contains(error, "E-SEGMENT-TARGETS-DIFFER") &&
           contains(error,
                    "the segments predict different target fields, \"y\" (Segment #1) and \"z\" (Segment "
                    "#2), under multipleModelMethod=\"" +
                        method + "\"") &&
           contains(error, "MultipleModels.html: ");
  };
  for (const char* method : {"average", "weightedAverage", "median", "weightedMedian", "sum", "weightedSum"}) {
    const std::string doc = mining(method, y, seg("y", "1") + seg("z", "10"));
    const std::string error = load_error(doc);
    CHECK(segments_differ(error, method));
    // The line is the second segment's target MiningField's.
    CHECK(contains(error, "line " + std::to_string(line_of(doc, "<MiningField name=\"z\" usageType=\"target\"")) +
                              ": E-SEGMENT-TARGETS-DIFFER"));
    CHECK(segments_differ(load_error(mining(method, y_z, seg("y") + seg("z"))), method));
  }
  CHECK(contains(load_error(mining("sum", y, seg("y") + seg("z"))),
                 "\"The first six methods are applied to the predicted values of all models for which the "
                 "predicate evaluates to true\""));
  CHECK(contains(load_error(mining("average", y, seg("y") + seg("z"))),
                 "\"For the first seven combination methods the models in all segments must have the same target "
                 "variable\""));
  // The classification methods (majorityVote, weightedMajorityVote, max).
  {
    const auto cseg = [](const std::string& target) {
      return R"(<Segment><True/><RegressionModel functionName="classification" normalizationMethod="softmax"><MiningSchema><MiningField name="x"/><MiningField name=")" +
             target +
             R"(" usageType="target"/></MiningSchema><RegressionTable intercept="0" targetCategory="a"><NumericPredictor name="x" coefficient="1"/></RegressionTable><RegressionTable intercept="0" targetCategory="b"/></RegressionModel></Segment>)";
    };
    const auto cmining = [&](const std::string& method, const std::string& segments) {
      return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
<DataDictionary><DataField name="x" optype="continuous" dataType="double"/><DataField name="y" optype="categorical" dataType="string"><Value value="a"/><Value value="b"/></DataField><DataField name="z" optype="categorical" dataType="string"><Value value="a"/><Value value="b"/></DataField></DataDictionary>
<MiningModel functionName="classification"><MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/><MiningField name="z" usageType="supplementary"/></MiningSchema>
<Segmentation multipleModelMethod=")" +
             method + "\">" + segments + "</Segmentation></MiningModel></PMML>";
    };
    for (const char* method : {"majorityVote", "weightedMajorityVote", "max", "average"}) {
      CHECK(segments_differ(load_error(cmining(method, cseg("y") + cseg("z"))), method));
      CHECK(load_error(cmining(method, cseg("y") + cseg("y"))).empty());
    }
  }
  // Load as before: one target in every segment, a segment without a target
  // MiningField (it predicts the MiningModel's target, D105), and the
  // methods that return a segment's own result (P6.50).
  CHECK(at_x(mining("average", y, seg("y", "1") + seg("y", "10")), "2") == "7.5");
  CHECK(load_error(mining("sum", y, seg("") + seg("z"))).empty());
  CHECK(at_x(mining("selectFirst", y, seg("y", "1") + seg("z", "10")), "2") == "3.0");
  CHECK(at_x(mining("modelChain", y_z, seg("y", "1") + seg("z", "10")), "2") == "N/A");
  CHECK(load_error(mining("selectAll", y_z, seg("y") + seg("z"))).empty());
  // Nested MiningModels: each Segmentation is checked by its own method.
  // An aggregating MiningModel inside a selectFirst one: an error.
  CHECK(segments_differ(load_error(mining("selectFirst", y, nested("average", y, seg("y") + seg("z")))), "average"));
  // A selectFirst MiningModel predicting z inside an average beside a
  // segment predicting y: its target MiningField names z, an error.
  CHECK(segments_differ(
      load_error(mining("average", y,
                        seg("y") + nested("selectFirst", R"(<MiningField name="z" usageType="target"/>)", seg("z")))),
      "average"));
  // A selectFirst MiningModel inside a sum, its segments predicting y and
  // z, its own target y like the sum's other segment: loads.
  CHECK(load_error(mining("sum", y, seg("y") + nested("selectFirst", y, seg("y") + seg("z")))).empty());

  // (2) and (3): AssociationModel.
  const auto association = [](const std::string& items, const std::string& itemsets, const std::string& rules,
                              bool basket) {
    const std::string dd = basket ? R"(<DataField name="tid" optype="categorical" dataType="string"/>
<DataField name="item" optype="categorical" dataType="string"/>)"
                                  : R"(<DataField name="a" optype="continuous" dataType="integer"/>
<DataField name="b" optype="continuous" dataType="integer"/>
<DataField name="c" optype="continuous" dataType="integer"/>)";
    const std::string mining_schema = basket
                                          ? R"(<MiningField name="tid" usageType="group"/><MiningField name="item"/>)"
                                          : R"(<MiningField name="a"/><MiningField name="b"/><MiningField name="c"/>)";
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML version="4.4" xmlns="http://www.dmg.org/PMML-4_4"><Header/>
<DataDictionary>)" +
           dd + R"(</DataDictionary>
<AssociationModel functionName="associationRules" numberOfTransactions="10" minimumSupport="0.1" minimumConfidence="0.1" numberOfItems="3" numberOfItemsets="3" numberOfRules="2">
<MiningSchema>)" +
           mining_schema + R"(</MiningSchema>
<Output><OutputField name="rid" feature="entityId" rank="1" dataType="string" optype="categorical" algorithm="recommendation"/></Output>
)" + items +
           "\n" + itemsets + "\n" + rules + "\n</AssociationModel></PMML>";
  };
  const std::string items = R"(<Item id="1" value="a"/><Item id="2" value="b"/><Item id="3" value="c"/>)";
  const std::string itemsets =
      R"(<Itemset id="A"><ItemRef itemRef="1"/></Itemset><Itemset id="B"><ItemRef itemRef="2"/></Itemset><Itemset id="C"><ItemRef itemRef="3"/></Itemset>)";
  const auto rule = [](const std::string& attributes, const std::string& confidence = "0.5") {
    return "<AssociationRule " + attributes + " support=\"0.5\" confidence=\"" + confidence + "\"/>";
  };
  const std::string r1 = rule(R"(id="R1" antecedent="A" consequent="C")");
  // AssociationRules.html: id "An identification to uniquely identify an
  // association rule". JPMML 1.7.7 refuses the document ("Attribute with
  // value AssociationRule@id=R1 is not valid"; "AssociationRule@id=1").
  const auto rule_id_twice = [](const std::string& error, const std::string& what) {
    return contains(error, "E-KEY-DUPLICATE: AssociationModel: " + what) &&
           contains(error,
                    "(AssociationRules.html: id \"An identification to uniquely identify an association "
                    "rule\"; one element per id: P6.56, decision (23a))");
  };
  // AssociationRules.html: itemRef "Contains the identification of an
  // item"; antecedent "The id value of the itemset which is the antecedent
  // of the rule" (consequent alike). Base: a record needing the itemset
  // failed ("unordered_map::at: key not found"). JPMML 1.7.7 fails every
  // record for an unknown antecedent or consequent ("Attribute with value
  // AssociationRule@antecedent=Z is not valid") and ignores an unknown
  // ItemRef (D108).
  const auto ref_unknown = [](const std::string& error, const std::string& what, std::size_t line) {
    return contains(error, "line " + std::to_string(line) + ": E-ASSOCIATION-REF-UNKNOWN AssociationModel: ") &&
           contains(error, what);
  };
  for (const bool basket : {false, true}) {
    CHECK(rule_id_twice(
        load_error(association(items, itemsets, r1 + rule(R"(id="R1" antecedent="B" consequent="C")", "0.6"), basket)),
        "AssociationRules 1 and 2 name id \"R1\" twice"));
    // One rule written twice: one id twice.
    CHECK(rule_id_twice(load_error(association(items, itemsets, r1 + r1, basket)),
                        "AssociationRules 1 and 2 name id \"R1\" twice"));
    // Design item P6.62 (decision (27a)): the message is the binder's
    // report's (bind::OneRulePerId, test/bind_report.cc
    // p6.62-rule-*): both rules, the id, which one has no id, the spec text.
    CHECK(contains(load_error(association(items, itemsets, r1 + r1, basket)),
                   "E-KEY-DUPLICATE: AssociationModel: AssociationRules 1 and 2 name id \"R1\" twice "
                   "(AssociationRules.html: id \"An identification to uniquely identify an association rule\"; one "
                   "element per id: P6.56, decision (23a))"));
    // A rule without id has its position as its id (entityId).
    CHECK(rule_id_twice(
        load_error(association(
            items, itemsets, rule(R"(antecedent="A" consequent="C")") + rule(R"(id="1" antecedent="B" consequent="C")"),
            basket)),
        "AssociationRules 1 and 2 name id \"1\" twice (rule 1 has no id: its position) (AssociationRules.html"));
    CHECK(rule_id_twice(
        load_error(association(
            items, itemsets,
            r1 + rule(R"(id="3" antecedent="A" consequent="C")") + rule(R"(antecedent="B" consequent="C")"), basket)),
        "AssociationRules 2 and 3 name id \"3\" twice (rule 3 has no id: its position) (AssociationRules.html"));
    // Ids are xs:string: "R1" and "R1 " are two ids; two rules without id
    // are rules 1 and 2; one antecedent and consequent under two ids is two
    // rules (the spec does not constrain it).
    CHECK(load_error(association(items, itemsets, r1 + rule(R"(id="R1 " antecedent="B" consequent="C")"), basket))
              .empty());
    CHECK(load_error(association(items, itemsets,
                                 rule(R"(antecedent="A" consequent="C")") + rule(R"(antecedent="B" consequent="C")"),
                                 basket))
              .empty());
    CHECK(load_error(association(items, itemsets, r1 + rule(R"(id="R2" antecedent="A" consequent="C")"), basket))
              .empty());

    {
      const std::string doc = association(items, itemsets, rule(R"(id="R1" antecedent="Z" consequent="C")"), basket);
      CHECK(ref_unknown(load_error(doc),
                        "antecedent \"Z\" of AssociationRule 1 names no Itemset of the model (AssociationRules.html: "
                        "antecedent \"The id value of the itemset which is the antecedent of the rule\"",
                        line_of(doc, "<AssociationRule")));
    }
    {
      const std::string doc =
          association(items, itemsets, r1 + rule(R"(id="R2" antecedent="B" consequent="1")"), basket);
      CHECK(ref_unknown(load_error(doc), "consequent \"1\" of AssociationRule 2 names no Itemset of the model",
                        line_of(doc, "<AssociationRule")));
    }
    // An ItemRef naming no Item: in an antecedent, a consequent, or an
    // Itemset no rule uses; an Itemset id is no Item id.
    for (
        const std::string& sets :
        {std::string(
             R"(<Itemset id="A"><ItemRef itemRef="1"/><ItemRef itemRef="9"/></Itemset><Itemset id="C"><ItemRef itemRef="3"/></Itemset>)"),
         std::string(
             R"(<Itemset id="A"><ItemRef itemRef="1"/></Itemset><Itemset id="C"><ItemRef itemRef="9"/></Itemset>)"),
         itemsets + R"(<Itemset id="U"><ItemRef itemRef="9"/></Itemset>)"}) {
      const std::string doc = association(items, sets, r1, basket);
      CHECK(ref_unknown(load_error(doc), "itemRef \"9\" of Itemset ", line_of(doc, "<Itemset")));
      CHECK(contains(load_error(doc),
                     "names no Item of the model (AssociationRules.html: itemRef \"Contains the "
                     "identification of an item\""));
    }
    {
      const std::string doc =
          association(items, itemsets + R"(<Itemset id="D"><ItemRef itemRef="A"/></Itemset>)", r1, basket);
      CHECK(ref_unknown(load_error(doc), "itemRef \"A\" of Itemset \"D\" names no Item", line_of(doc, "<Itemset")));
    }
    CHECK(contains(
        load_error(association(
            items,
            R"(<Itemset id="A"><ItemRef itemRef="1 "/></Itemset><Itemset id="C"><ItemRef itemRef="3"/></Itemset>)", r1,
            basket)),
        "E-ASSOCIATION-REF-UNKNOWN"));
    // Every reference known: loads and scores.
    CHECK(load_error(association(items, itemsets, r1, basket)).empty());
  }
  if (load_error(association(items, itemsets, r1, false)).empty()) {
    cpmml::Model model = load(association(items, itemsets, r1, false));
    CHECK(model.evaluate({{"a", "1"}, {"b", "0"}, {"c", "0"}}).as_string() == "c");
  }

  // (4) Regression.html, Valid combinations: "classification with an
  // ordinal target logit, probit, cauchit, cloglog, loglog, none >1";
  // "classification with a binary target logit, probit, cauchit, cloglog,
  // loglog 2"; "classification other any ERROR". JPMML 1.7.7 scores logit
  // (x = 0: b with 0.2888, 0.4223) and refuses the other four (D102).
  const auto cls = [](const std::string& method, const std::string& optype, const std::string& mining_optype,
                      bool three) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
<DataDictionary><DataField name="x" optype="continuous" dataType="double"/><DataField name="y" optype=")" +
           optype +
           R"(" dataType="string"><Value value="a"/><Value value="b"/><Value value="c"/></DataField></DataDictionary>
<RegressionModel functionName="classification" normalizationMethod=")" +
           method + R"("><MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target")" +
           (mining_optype.empty() ? std::string() : " optype=\"" + mining_optype + "\"") + R"(/></MiningSchema>
<RegressionTable targetCategory="a" intercept="0"><NumericPredictor name="x" coefficient="1"/></RegressionTable>)" +
           (three
                ? R"(<RegressionTable targetCategory="b" intercept="1"><NumericPredictor name="x" coefficient="1"/></RegressionTable><RegressionTable targetCategory="c" intercept="0"/>)"
                : R"(<RegressionTable targetCategory="b" intercept="0"/>)") +
           "</RegressionModel></PMML>";
  };
  const auto link_error = [](const std::string& error, const std::string& method) {
    return contains(error, "line 4: E-NORMALIZATION-LINK-CATEGORICAL RegressionModel: ") &&
           contains(error, "normalizationMethod=\"" + method +
                               "\" with 3 RegressionTables and a target that is not ordinal is no valid "
                               "combination (Regression.html, Valid combinations: ") &&
           contains(error, "\"classification other any ERROR\"");
  };
  for (const char* method : {"logit", "probit", "cloglog", "loglog", "cauchit"}) {
    CHECK(link_error(load_error(cls(method, "categorical", "", true)), method));
    // The MiningField's optype decides (MiningSchema.html: it "overrides the
    // corresponding value in the DataField").
    CHECK(link_error(load_error(cls(method, "ordinal", "categorical", true)), method));
    CHECK(load_error(cls(method, "categorical", "ordinal", true)).empty());
    CHECK(load_error(cls(method, "ordinal", "", true)).empty());
    CHECK(load_error(cls(method, "categorical", "", false)).empty());
  }
  for (const char* method : {"softmax", "simplemax", "none"})
    CHECK(load_error(cls(method, "categorical", "", true)).empty());
  // An ordinal target scores the cumulative form, as before: y = (x, x + 1,
  // 0) at x = 0, P(a) = F(0) = 0.5 (JPMML 1.7.7 alike).
  if (load_error(cls("logit", "ordinal", "", true)).empty()) {
    cpmml::Model model = load(cls("logit", "ordinal", "", true));
    const auto result = model.evaluate(cpmml::Input{{"x", "0"}});
    CHECK(result.as_string() == "a");
  }
  // In a segment: the segment's RegressionModel is checked in its own scope.
  {
    std::string inner = cls("probit", "categorical", "", true);
    inner = inner.substr(inner.find("<RegressionModel"));
    inner = inner.substr(0, inner.find("</PMML>"));
    const std::string doc = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
<DataDictionary><DataField name="x" optype="continuous" dataType="double"/><DataField name="y" optype="categorical" dataType="string"><Value value="a"/><Value value="b"/><Value value="c"/></DataField></DataDictionary>
<MiningModel functionName="classification"><MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>
<Segmentation multipleModelMethod="selectFirst"><Segment><True/>)" +
                            inner + "</Segment></Segmentation></MiningModel></PMML>";
    CHECK(contains(load_error(doc), "E-NORMALIZATION-LINK-CATEGORICAL"));
  }
}

// Design item P6.64 (decision (29a)): one property per value of a DataField.
// A Value listed twice under two properties (valid, invalid, missing) is
// E-KEY-DUPLICATE, the binder's report's message too (bind::OnePropertyPerValue;
// test/bind_report.cc p6.64-*). One value by the field's type (§3.4 K1): "1"
// and "1.0" of a double or integer field, "0" and "-0" (12u), every NaN (7a),
// a float's one xs:float, "true" and "1" of a boolean, a text that is no
// value of the type ("?") by its text, a string's Value as written. Before
// P6.64 each loaded and the later Value changed what the earlier declared
// (JPMML 1.7.7 takes the first Value's property). The same property twice
// loads, as before; texts the P6.6b guard keeps apart stay two values.
static void datafield_value_properties() {
  const auto doc = [](const std::string& type, const std::string& optype, const std::string& values_xml) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary><DataField name="x" optype=")" +
           optype + R"(" dataType=")" + type + R"(">)" + values_xml +
           R"(</DataField><DataField name="y" optype="continuous" dataType="double"/></DataDictionary>
  <RegressionModel functionName="regression">
    <MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>
    <RegressionTable intercept="1"/>
  </RegressionModel>
</PMML>)";
  };
  const auto v = [](const std::string& text, const std::string& property) {
    return R"(<Value value=")" + text + "\"" + (property.empty() ? "" : " property=\"" + property + "\"") + "/>";
  };
  const std::string basis =
      " (DataDictionary.html: \"Mining models distinguish three properties of values\", \"Valid value: A value "
      "which is neither missing nor invalid\"; one property per value: P6.64, decision (29a))";
  const auto twice = [&](std::size_t i, std::size_t j, const std::string& first, const std::string& second,
                         const std::string& p, const std::string& q) {
    return "E-KEY-DUPLICATE: DataField \"x\": Values " + std::to_string(i) + " and " + std::to_string(j) +
           " name value \"" + first + "\" twice, as " + p + " and as " + q +
           (first == second ? std::string() : " (written \"" + first + "\" and \"" + second + "\")") + basis;
  };
  // Strings: as written.
  CHECK(load_error(doc("string", "categorical", v("a", "") + v("b", "") + v("a", "invalid"))) ==
        twice(1, 3, "a", "a", "valid", "invalid"));
  CHECK(load_error(doc("string", "categorical", v("a", "invalid") + v("b", "") + v("a", ""))) ==
        twice(1, 3, "a", "a", "invalid", "valid"));
  CHECK(load_error(doc("string", "categorical", v("a", "missing") + v("a", "valid"))) ==
        twice(1, 2, "a", "a", "missing", "valid"));
  CHECK(load_error(doc("string", "categorical", v("a", "invalid") + v("a", "missing"))) ==
        twice(1, 2, "a", "a", "invalid", "missing"));
  CHECK(load_error(doc("string", "ordinal", v("a", "") + v("b", "") + v("a ", "") + v("a ", "missing"))) ==
        twice(3, 4, "a ", "a ", "valid", "missing"));
  // The first pair only: Values 1, 2 conflict before 3, 4.
  CHECK(load_error(doc("string", "categorical", v("b", "") + v("b", "invalid") + v("a", "") + v("a", "invalid"))) ==
        twice(1, 2, "b", "b", "valid", "invalid"));
  CHECK(loads(doc("string", "categorical", v("a", "") + v("b", "") + v("a ", "invalid"))));   // two texts (P6.6b)
  CHECK(loads(doc("string", "categorical", v("a ", "") + v("b", "") + v("a&#9;", "invalid"))));  // two texts
  CHECK(loads(doc("string", "categorical", v("1", "") + v("b", "") + v("1.0", "invalid"))));  // strings
  // Numbers: the field's type.
  CHECK(load_error(doc("double", "continuous", v("1", "") + v("5", "") + v("1.0", "invalid"))) ==
        twice(1, 3, "1", "1.0", "valid", "invalid"));
  CHECK(load_error(doc("double", "continuous", v("0", "") + v("-0", "invalid"))) ==
        twice(1, 2, "0", "-0", "valid", "invalid"));
  CHECK(load_error(doc("double", "continuous", v("NaN", "") + v("5", "") + v(" NaN ", "missing"))) ==
        twice(1, 3, "NaN", " NaN ", "valid", "missing"));
  CHECK(load_error(doc("double", "continuous", v("-999", "missing") + v("-9.99e2", "invalid"))) ==
        twice(1, 2, "-999", "-9.99e2", "missing", "invalid"));
  CHECK(load_error(doc("double", "continuous", v("INF", "") + v("+INF", "invalid"))) ==
        twice(1, 2, "INF", "+INF", "valid", "invalid"));
  CHECK(load_error(doc("double", "continuous", v("?", "invalid") + v("?", "missing"))) ==
        twice(1, 2, "?", "?", "invalid", "missing"));
  CHECK(load_error(doc("integer", "continuous", v("4", "") + v("5", "") + v("4.0", "invalid"))) ==
        twice(1, 3, "4", "4.0", "valid", "invalid"));
  CHECK(load_error(doc("float", "continuous", v("0.1", "") + v("0.100000001", "missing"))) ==
        twice(1, 2, "0.1", "0.100000001", "valid", "missing"));
  CHECK(load_error(doc("boolean", "categorical", v("true", "") + v("false", "") + v("1", "invalid"))) ==
        twice(1, 3, "true", "1", "valid", "invalid"));
  CHECK(load_error(doc("date", "continuous", v("1", "missing") + v("1.0", "invalid"))) ==
        twice(1, 2, "1", "1.0", "missing", "invalid"));
  CHECK(loads(doc("float", "continuous", v("0.1", "") + v("0.1000001", "invalid"))));  // two floats
  CHECK(loads(doc("double", "continuous", v("0", "") + v("1e-320", "invalid"))));      // a subnormal, not 0
  CHECK(loads(doc("double", "continuous", v("?", "missing") + v("? ", "invalid"))));   // two texts
  // One property twice: one value, as before P6.64.
  CHECK(loads(doc("string", "categorical", v("a", "") + v("b", "") + v("a", ""))));
  CHECK(loads(doc("string", "categorical", v("a", "invalid") + v("a", "invalid"))));
  CHECK(loads(doc("double", "continuous", v("-999", "missing") + v("-999.0", "missing"))));
  CHECK(loads(doc("double", "continuous", v("1", "") + v("5", "") + v("1.0", ""))));

  // Decision (29b): lexical::without_trailing_blanks_distinct looks up only
  // the texts with a trailing blank; its result is the P6.63 loop's, below
  // (copied from P6.63 as the reference), on the P6.63 cases and on random
  // tables over a small alphabet that makes blanks, duplicates and
  // collisions frequent.
  const auto p6_63 = [](std::vector<std::string> texts) {
    if (std::none_of(texts.begin(), texts.end(), [](const std::string& t) { return lexical::has_trailing_blank(t); }))
      return texts;
    const std::vector<std::string> written = texts;
    std::vector<std::string> given;
    for (std::size_t i = 0; i < texts.size(); i++) {
      std::string& text = texts[i];
      const auto earlier = std::find(written.begin(), written.begin() + static_cast<std::ptrdiff_t>(i), written[i]);
      if (earlier != written.begin() + static_cast<std::ptrdiff_t>(i)) {
        text = given[static_cast<std::size_t>(earlier - written.begin())];
        given.push_back(text);
        continue;
      }
      const std::string_view shortened = lexical::without_trailing_blanks(text);
      if (shortened.size() != text.size() && std::find(written.begin(), written.end(), shortened) == written.end() &&
          std::find(given.begin(), given.end(), shortened) == given.end())
        text.resize(shortened.size());
      given.push_back(text);
    }
    return texts;
  };
  using Texts = std::vector<std::string>;
  const std::vector<std::pair<Texts, Texts>> cases = {
      {{"a ", "a "}, {"a", "a"}},
      {{"a ", "b", "a "}, {"a", "b", "a"}},
      {{"a ", "a\t", "a "}, {"a", "a\t", "a"}},
      {{"a ", "a", "a "}, {"a ", "a", "a "}},
      {{"a", "a "}, {"a", "a "}},
      {{"a ", "a\t"}, {"a", "a\t"}},
      {{"a ", "b "}, {"a", "b"}},
      {{"p ", "p "}, {"p", "p"}},
      {{"p", "p "}, {"p", "p "}},
      {{"a", "b"}, {"a", "b"}},
      {{"a  ", "a ", "a"}, {"a  ", "a ", "a"}},
      {{"a  ", "a "}, {"a", "a "}},
      {{" ", "", " "}, {" ", "", " "}},
      {{" ", " "}, {"", ""}},
  };
  for (const auto& [in, out] : cases) CHECK(lexical::without_trailing_blanks_distinct(in) == out && p6_63(in) == out);
  std::uint32_t seed = 64;
  const auto next = [&seed]() { return seed = seed * 1664525u + 1013904223u; };
  const std::vector<std::string> pieces = {"", "a", "b", "ab", " a"};
  const std::vector<std::string> blanks = {"", "", " ", "\t", "  ", " \t", "\n"};
  std::size_t differ = 0;
  for (int round = 0; round < 20000; round++) {
    Texts texts(1 + next() % 8);
    for (auto& t : texts) t = pieces[(next() >> 8) % pieces.size()] + blanks[(next() >> 8) % blanks.size()];
    if (lexical::without_trailing_blanks_distinct(texts) != p6_63(texts)) differ++;
  }
  CHECK(differ == 0);
}

// Design item P6.66 (decision (31b); B119, B120, B121, B145, B146): the
// nodes a NeuralNetwork's Cons and NeuralOutputs name, one rule for the
// engine and the binder's report (bind::neural_topology; test/bind_report.cc
// p6.66-*). NeuralNetwork.html: "The neuron identified by from may be part
// of any layer"; "an output neuron is defined by a Neuron"; "NN-NEURON-IDs of
// all nodes must be unique across the combined set of NeuralInput and Neuron
// nodes. The from attributes of connections and NeuralOutputs refer to these
// identifiers". Scores hand-computed from the spec, JPMML 1.7.7 alike.
static void neural_network_layers() {
  // A regression network over x1, x2 (NeuralInputs i1, i2) predicting y from
  // the neuron `output`.
  const auto net = [](const std::string& layers, const std::string& output) {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
<DataDictionary><DataField name="x1" optype="continuous" dataType="double"/><DataField name="x2" optype="continuous" dataType="double"/><DataField name="y" optype="continuous" dataType="double"/></DataDictionary>
<NeuralNetwork functionName="regression" activationFunction="identity">
<MiningSchema><MiningField name="x1"/><MiningField name="x2"/><MiningField name="y" usageType="target"/></MiningSchema>
<NeuralInputs><NeuralInput id="i1"><DerivedField optype="continuous" dataType="double"><FieldRef field="x1"/></DerivedField></NeuralInput><NeuralInput id="i2"><DerivedField optype="continuous" dataType="double"><FieldRef field="x2"/></DerivedField></NeuralInput></NeuralInputs>
)" + layers + R"(<NeuralOutputs><NeuralOutput outputNeuron=")" + output +
           R"("><DerivedField optype="continuous" dataType="double"><FieldRef field="y"/></DerivedField></NeuralOutput></NeuralOutputs></NeuralNetwork></PMML>)";
  };
  const auto neuron = [](const std::string& id, const std::vector<std::pair<std::string, std::string>>& cons,
                         const std::string& bias = "0") {
    std::string s = "<Neuron id=\"" + id + "\" bias=\"" + bias + "\">";
    for (const auto& [from, weight] : cons) s += "<Con from=\"" + from + "\" weight=\"" + weight + "\"/>";
    return s + "</Neuron>";
  };
  const auto layer = [](const std::string& neurons, const std::string& attributes = "") {
    return "<NeuralLayer" + attributes + ">" + neurons + "</NeuralLayer>\n";
  };
  // h1 = 2 x1 + 0.5, h2 = 0.25 - x2.
  const std::string l1 = layer(neuron("h1", {{"i1", "2"}}, "0.5") + neuron("h2", {{"i2", "-1"}}, "0.25"));
  const auto y = [](cpmml::Model& model, const char* x1, const char* x2) {
    return model.evaluate(cpmml::Input{{"x1", x1}, {"x2", x2}}).as_double();
  };
  const auto near = [](double a, double b) { return std::abs(a - b) <= 1e-12 * std::max(1.0, std::abs(b)); };
  // B119: a Con from a NeuralInput past the first layer counts (it was
  // dropped: 2.5 - 5.25 + 0.125 = -2.625 at (1, 2)).
  {
    cpmml::Model model = load(net(l1 + layer(neuron("o", {{"h1", "1"}, {"h2", "3"}, {"i2", "10"}}, "0.125")), "o"));
    CHECK(y(model, "1", "2") == 17.375);  // 2.5 + 3 (-1.75) + 10 (2) + 0.125
    CHECK(y(model, "-3", "0.5") == -1.125);
  }
  // B119: a Con from a layer before the previous one (o reads h2 of layer 1).
  {
    cpmml::Model model = load(net(l1 + layer(neuron("g", {{"h1", "1"}})) + layer(neuron("o", {{"g", "2"}, {"h2", "100"}})), "o"));
    CHECK(y(model, "1", "2") == -170.0);  // 2 (2.5) + 100 (-1.75); it was 5
    CHECK(y(model, "-3", "0.5") == -36.0);
  }
  // B119 through activations: tanh, logistic, then identity over g, h2, i1.
  {
    cpmml::Model model = load(net(
        layer(neuron("h1", {{"i1", "0.5"}, {"i2", "-0.25"}}, "0.1") + neuron("h2", {{"i2", "0.75"}}, "-0.2"),
              " activationFunction=\"tanh\"") +
            layer(neuron("g", {{"h1", "1.5"}, {"h2", "-0.5"}}, "0.3"), " activationFunction=\"logistic\"") +
            layer(neuron("o", {{"g", "2"}, {"h2", "1"}, {"i1", "-0.75"}}, "0.05")),
        "o"));
    for (const auto& [x1, x2] : {std::pair{1.0, 2.0}, std::pair{-3.0, 0.5}}) {
      const double h1 = std::tanh(0.5 * x1 - 0.25 * x2 + 0.1), h2 = std::tanh(0.75 * x2 - 0.2);
      const double g = 1 / (1 + std::exp(-(1.5 * h1 - 0.5 * h2 + 0.3)));
      CHECK(near(y(model, std::to_string(x1).c_str(), std::to_string(x2).c_str()), 2 * g + h2 - 0.75 * x1 + 0.05));
    }
  }
  // B119, radialBasis: a Con from an earlier level adds its coordinate (r
  // reads h1, h2 and i2; altitude 2, fan-in 3, width 1.5).
  {
    cpmml::Model model = load(net(
        l1 + layer(R"(<Neuron id="r" width="1.5"><Con from="h1" weight="1"/><Con from="h2" weight="0"/><Con from="i2" weight="3"/></Neuron>)",
                   " activationFunction=\"radialBasis\" altitude=\"2\""),
        "r"));
    const double z = ((2.5 - 1) * (2.5 - 1) + 1.75 * 1.75 + (2.0 - 3) * (2.0 - 3)) / (2 * 1.5 * 1.5);
    CHECK(near(y(model, "1", "2"), std::exp(3 * std::log(2.0) - z)));
  }
  // B120: an output neuron of a hidden layer is read (it read 0.0).
  {
    cpmml::Model model = load(net(l1 + layer(neuron("o", {{"h1", "1"}})), "h2"));
    CHECK(y(model, "1", "2") == -1.75);
    CHECK(y(model, "-3", "0.5") == -0.25);
  }
  // B120 through a selectAll segment (Segment::predict, predict_raw), a
  // classification network whose outputs are layer 1's (softmax).
  {
    const std::string segment = R"(<NeuralNetwork functionName="classification" activationFunction="identity">
<MiningSchema><MiningField name="x1"/><MiningField name="c" usageType="target"/></MiningSchema>
<NeuralInputs><NeuralInput id="i1"><DerivedField optype="continuous" dataType="double"><FieldRef field="x1"/></DerivedField></NeuralInput></NeuralInputs>
<NeuralLayer normalizationMethod="softmax"><Neuron id="n0" bias="0"><Con from="i1" weight="1"/></Neuron><Neuron id="n1" bias="0.5"><Con from="i1" weight="0"/></Neuron></NeuralLayer>
<NeuralLayer><Neuron id="o" bias="0"><Con from="n0" weight="1"/></Neuron></NeuralLayer>
<NeuralOutputs><NeuralOutput outputNeuron="n0"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="c" value="a"/></DerivedField></NeuralOutput>
<NeuralOutput outputNeuron="n1"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="c" value="b"/></DerivedField></NeuralOutput></NeuralOutputs></NeuralNetwork>)";
    const std::string document = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
<DataDictionary><DataField name="x1" optype="continuous" dataType="double"/><DataField name="c" optype="categorical" dataType="string"><Value value="a"/><Value value="b"/></DataField></DataDictionary>
<MiningModel functionName="classification"><MiningSchema><MiningField name="x1"/><MiningField name="c" usageType="target"/></MiningSchema>
<Segmentation multipleModelMethod="selectAll"><Segment><True/>)" +
                                 segment + R"(</Segment></Segmentation></MiningModel></PMML>)";
    cpmml::Model model = load(document);
    CHECK(model.evaluate(cpmml::Input{{"x1", "2"}}).as_string() == "[a]");   // (2, 0.5): it was a tie of 0.0s
    CHECK(model.evaluate(cpmml::Input{{"x1", "-1"}}).as_string() == "[b]");  // (-1, 0.5): it was [a]
  }
  // A class probability of a hidden simplemax layer is +0, as the output
  // layer's (D91): (0, -2) / -2 gives P(a) 0.0, not -0.0 (JPMML 1.7.7 0.0,
  // `p6zc/p6_66_neuralnetwork_layers/probe/hid_simplemax_zero`).
  {
    const std::string document = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
<DataDictionary><DataField name="x1" optype="continuous" dataType="double"/><DataField name="c" optype="categorical" dataType="string"><Value value="a"/><Value value="b"/></DataField></DataDictionary>
<NeuralNetwork functionName="classification" activationFunction="identity">
<MiningSchema><MiningField name="x1"/><MiningField name="c" usageType="target"/></MiningSchema>
<Output><OutputField name="pa" feature="probability" value="a" dataType="double"/></Output>
<NeuralInputs><NeuralInput id="i1"><DerivedField optype="continuous" dataType="double"><FieldRef field="x1"/></DerivedField></NeuralInput></NeuralInputs>
<NeuralLayer normalizationMethod="simplemax"><Neuron id="n0" bias="0"><Con from="i1" weight="1"/></Neuron><Neuron id="n1" bias="-2"><Con from="i1" weight="0"/></Neuron></NeuralLayer>
<NeuralLayer><Neuron id="o" bias="0"><Con from="n0" weight="1"/></Neuron></NeuralLayer>
<NeuralOutputs><NeuralOutput outputNeuron="n0"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="c" value="a"/></DerivedField></NeuralOutput>
<NeuralOutput outputNeuron="n1"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="c" value="b"/></DerivedField></NeuralOutput></NeuralOutputs></NeuralNetwork></PMML>)";
    cpmml::Model model = load(document);
    const auto result = model.evaluate(cpmml::Input{{"x1", "0"}});
    CHECK(result.as_string() == "b");
    CHECK(result.num_outputs().count("pa") && result.num_outputs().at("pa") == 0 &&
          !std::signbit(result.num_outputs().at("pa")));
  }
  // The load errors, each the binder's report's message too.
  const std::string recurrent =
      ": a recurrent connection, whose activation a record does not have when the neuron is computed "
      "(NeuralNetwork.html: \"All output activations for neurons in some layer L are evaluated before computation "
      "proceeds to the next layer L+1. Note that this allows for recurrent networks where outputs of neurons in "
      "layer L+i can be used as input in layer L where L+i > L. The model does not define a specific evaluation "
      "order for neurons within a layer\"; P6.66, B119)";
  const std::string ids =
      " (NeuralNetwork.html: \"NN-NEURON-IDs of all nodes must be unique across the combined set of NeuralInput and "
      "Neuron nodes\"; one node per id: P6.66, B146)";
  const std::string refer = "(NeuralNetwork.html: \"The from attributes of connections and NeuralOutputs refer to "
                            "these identifiers\"; P6.66, ";
  CHECK(load_error(net(l1 + layer(neuron("o", {{"h1", "1"}, {"zz", "5"}})), "o")) ==
        "E-NEURON-REF-UNKNOWN: NeuralNetwork: Con 2 of Neuron \"o\" (Neuron 1 of NeuralLayer 2), from \"zz\", names "
        "no NeuralInput or Neuron of the model " + refer + "B119)");
  CHECK(load_error(net(l1 + layer(neuron("g", {{"h1", "1"}}) + neuron("o", {{"g", "2"}})), "o")) ==
        "E-NEURON-REF-INVALID: NeuralNetwork: Con 1 of Neuron \"o\" (Neuron 2 of NeuralLayer 2), from \"g\", names "
        "Neuron 1 of NeuralLayer 2, of its own layer" + recurrent);
  CHECK(load_error(net(l1 + layer(neuron("o", {{"h1", "1"}, {"o", "1"}})), "o")) ==
        "E-NEURON-REF-INVALID: NeuralNetwork: Con 2 of Neuron \"o\" (Neuron 1 of NeuralLayer 2), from \"o\", names "
        "Neuron 1 of NeuralLayer 2, of its own layer" + recurrent);
  CHECK(load_error(net(layer(neuron("h1", {{"i1", "2"}, {"o", "1"}})) + layer(neuron("o", {{"h1", "1"}})), "o")) ==
        "E-NEURON-REF-INVALID: NeuralNetwork: Con 2 of Neuron \"h1\" (Neuron 1 of NeuralLayer 1), from \"o\", names "
        "Neuron 1 of NeuralLayer 2, of a later layer" + recurrent);
  // B145: two Cons from one node (the later weight overwrote the earlier;
  // JPMML 1.7.7 sums them, D116).
  CHECK(load_error(net(l1 + layer(neuron("o", {{"h1", "1"}, {"h2", "2"}, {"h1", "3"}})), "o")) ==
        "E-KEY-DUPLICATE: NeuralNetwork: Cons 1 and 3 of Neuron \"o\" (Neuron 1 of NeuralLayer 2) both come from "
        "\"h1\", two weights of one connection (NeuralNetwork.html: \"Given a fixed neuron j, and Wi representing the "
        "weight on the connection from neuron i\"; one weight per connection: P6.66, B145)");
  // B146: one id twice (in one layer the base build wrote past the weights).
  CHECK(load_error(net(layer(neuron("h1", {{"i1", "2"}}) + neuron("h1", {{"i2", "-1"}})) + layer(neuron("o", {{"h1", "1"}})), "o")) ==
        "E-KEY-DUPLICATE: NeuralNetwork: Neuron 1 of NeuralLayer 1 and Neuron 2 of NeuralLayer 1 have one id \"h1\"" + ids);
  CHECK(load_error(net(l1 + layer(neuron("h1", {{"h2", "1"}})), "h1")) ==
        "E-KEY-DUPLICATE: NeuralNetwork: Neuron 1 of NeuralLayer 1 and Neuron 1 of NeuralLayer 2 have one id \"h1\"" + ids);
  CHECK(load_error(net(layer(neuron("i2", {{"i1", "2"}})) + layer(neuron("o", {{"i2", "1"}})), "o")) ==
        "E-KEY-DUPLICATE: NeuralNetwork: NeuralInput 2 and Neuron 1 of NeuralLayer 1 have one id \"i2\"" + ids);
  // B120: an outputNeuron naming no node, or a NeuralInput.
  CHECK(load_error(net(l1 + layer(neuron("o", {{"h1", "1"}})), "zz")) ==
        "E-NEURON-REF-UNKNOWN: NeuralNetwork: NeuralOutput 1's outputNeuron \"zz\" names no Neuron of the model " +
            refer + "B120)");
  CHECK(load_error(net(l1 + layer(neuron("o", {{"h1", "1"}})), "i2")) ==
        "E-NEURON-REF-INVALID: NeuralNetwork: NeuralOutput 1's outputNeuron \"i2\" names NeuralInput 2, not a Neuron "
        "(NeuralNetwork.html: \"While the activation of an input neuron is defined by the value of the corresponding "
        "input field, the activation of an output neuron is computed by the activation function. Therefore, an "
        "output neuron is defined by a Neuron\"; P6.66, B120)");
  // A required attribute absent is refused first, as before P6.66.
  CHECK(contains(load_error(net(l1 + layer("<Neuron bias=\"0\"><Con from=\"zz\" weight=\"1\"/></Neuron>"), "h1")),
                 "required attribute id"));
  CHECK(contains(load_error(net(l1 + layer("<Neuron id=\"o\"><Con weight=\"1\"/></Neuron>"), "o")),
                 "required attribute from"));

  // B121 (D95 (a) amended): a classification network's NormDiscrete output
  // of a field that is no target (here the input x, value b, neuron 3) is no
  // class of y; neuron 3 stays in the softmax. y's outputs a and b: x, -x.
  const auto classification = [](const std::string& outputs, const std::string& target = "<MiningField name=\"y\" usageType=\"target\"/>") {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
<DataDictionary><DataField name="x" optype="continuous" dataType="double"/><DataField name="y" optype="categorical" dataType="string"><Value value="a"/><Value value="b"/><Value value="c"/></DataField></DataDictionary>
<NeuralNetwork functionName="classification" activationFunction="identity" normalizationMethod="softmax">
<MiningSchema><MiningField name="x"/>)" + target + R"(</MiningSchema>
<Output><OutputField name="pb" feature="probability" value="b" dataType="double"/><OutputField name="pc" feature="probability" value="c" dataType="double"/></Output>
<NeuralInputs><NeuralInput id="0"><DerivedField optype="continuous" dataType="double"><FieldRef field="x"/></DerivedField></NeuralInput></NeuralInputs>
<NeuralLayer><Neuron id="1" bias="0"><Con from="0" weight="1"/></Neuron><Neuron id="2" bias="0"><Con from="0" weight="-1"/></Neuron><Neuron id="3" bias="0"><Con from="0" weight="2"/></Neuron></NeuralLayer>
<NeuralOutputs>)" + outputs + R"(</NeuralOutputs></NeuralNetwork></PMML>)";
  };
  const auto out = [](const char* neuron, const char* field, const char* value) {
    return std::string(R"(<NeuralOutput outputNeuron=")") + neuron +
           R"("><DerivedField optype="categorical" dataType="string"><NormDiscrete field=")" + field + R"(" value=")" +
           value + R"("/></DerivedField></NeuralOutput>)";
  };
  const std::string ya = out("1", "y", "a"), yb = out("2", "y", "b");
  const double sum = std::exp(1.0) + std::exp(-1.0) + std::exp(2.0);  // at x = 1
  for (const char* field : {"x", "zz"}) {
    // The value b of x: y's P(b) stays neuron 2's (it was neuron 3's, the
    // later entry of class b); c: no class of y (it was the prediction).
    for (const char* value : {"b", "c"}) {
      cpmml::Model model = load(classification(ya + yb + out("3", field, value)));
      const auto result = model.evaluate(cpmml::Input{{"x", "1"}});
      CHECK(result.as_string() == "a");
      CHECK(result.num_outputs().count("pb") && near(result.num_outputs().at("pb"), std::exp(-1.0) / sum));
      CHECK(result.num_outputs().count("pc") && result.num_outputs().at("pc") == 0.0);
    }
  }
  // Every output of a field that is no target: y has no prediction
  // (W-NEURAL-TARGET-NO-OUTPUT, D95 (b)).
  CHECK(load(classification(out("1", "x", "a") + out("2", "x", "b"))).evaluate(cpmml::Input{{"x", "1"}}).empty());
  // Without a target MiningField every output stays the target's (D95 (a)).
  CHECK(load(classification(ya + yb + out("3", "x", "c"), "")).evaluate(cpmml::Input{{"x", "1"}}).as_string() == "c");
  // An output of a field that is no target still needs its required
  // outputNeuron (pmml-4-4.xsd: use="required"), refused as before P6.66.
  CHECK(contains(load_error(classification(
                     ya + yb +
                     R"(<NeuralOutput><DerivedField optype="categorical" dataType="string"><NormDiscrete field="x" value="c"/></DerivedField></NeuralOutput>)")),
                 "NeuralOutput: required attribute outputNeuron is missing"));
}

// Design item P6.67 (decision (32b), (32c); B148, B147). (32b): a
// NeuralOutput whose field is no target of the model (NormContinuous,
// FieldRef, NormDiscrete; a FieldRef of a DerivedField read as that
// DerivedField) predicts no target, regression as classification
// (bind::neural_output_target, W-NEURAL-OUTPUT-UNUSED; NeuralNetwork.html:
// "For scoring the normalization for the target field is used to denormalize
// the predicted value in the output neuron"); before P6.67 it was the model
// target's, and the first output its prediction. (32c): a radialBasis
// Neuron's distance is taken over its own Cons only (NeuralNetwork.html: "Z
// = (Sum_i (output(i)-W_i)^2)/(2*width^2) where the sum is taken over all
// input units, W_i are the coordinates of the center stored in Con
// elements", f "the number of other units feeding into that unit"); before
// P6.67 a node it has no Con from was read at the coordinate 0. Scores
// hand-computed from the spec, JPMML 1.7.7 alike (probes
// p6zd/p6_67_neural_regression_unused_rbf_cons).
static void neural_regression_unused_rbf_cons() {
  // Over x1, x2 (i1, i2): o1 = 2 x1 + 0.5, o2 = -x2 + 0.25, o3 = x1 + x2.
  const auto doc = [](const std::string& function, const std::string& fields, const std::string& targets,
                      const std::string& outputs, const std::string& extra = "", const std::string& output = "") {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
<DataDictionary><DataField name="x1" optype="continuous" dataType="double"/><DataField name="x2" optype="continuous" dataType="double"/>)" +
           fields + R"(</DataDictionary>
<NeuralNetwork functionName=")" + function + R"(" activationFunction="identity">
<MiningSchema><MiningField name="x1"/><MiningField name="x2"/>)" + targets + "</MiningSchema>\n" + output + extra +
           R"(<NeuralInputs><NeuralInput id="i1"><DerivedField optype="continuous" dataType="double"><FieldRef field="x1"/></DerivedField></NeuralInput><NeuralInput id="i2"><DerivedField optype="continuous" dataType="double"><FieldRef field="x2"/></DerivedField></NeuralInput></NeuralInputs>
<NeuralLayer><Neuron id="o1" bias="0.5"><Con from="i1" weight="2"/></Neuron><Neuron id="o2" bias="0.25"><Con from="i2" weight="-1"/></Neuron><Neuron id="o3"><Con from="i1" weight="1"/><Con from="i2" weight="1"/></Neuron></NeuralLayer>
<NeuralOutputs>)" + outputs + R"(</NeuralOutputs></NeuralNetwork></PMML>)";
  };
  const auto fr = [](const char* neuron, const char* field) {
    return std::string(R"(<NeuralOutput outputNeuron=")") + neuron +
           R"("><DerivedField optype="continuous" dataType="double"><FieldRef field=")" + field +
           R"("/></DerivedField></NeuralOutput>)";
  };
  const auto nc = [](const char* neuron, const char* field) {
    return std::string(R"(<NeuralOutput outputNeuron=")") + neuron +
           R"("><DerivedField optype="continuous" dataType="double"><NormContinuous field=")" + field +
           R"("><LinearNorm orig="0" norm="0"/><LinearNorm orig="10" norm="1"/></NormContinuous></DerivedField></NeuralOutput>)";
  };
  const auto nd = [](const char* neuron, const char* field, const char* value) {
    return std::string(R"(<NeuralOutput outputNeuron=")") + neuron +
           R"("><DerivedField optype="categorical" dataType="string"><NormDiscrete field=")" + field + R"(" value=")" +
           value + R"("/></DerivedField></NeuralOutput>)";
  };
  const std::string y = R"(<DataField name="y" optype="continuous" dataType="double"/>)";
  const std::string ty = R"(<MiningField name="y" usageType="target"/>)";
  const cpmml::Input at{{"x1", "1"}, {"x2", "2"}};  // o1 2.5, o2 -1.75, o3 3
  // An output of an input first: y is o1's (it was o2's, 10 o3 = 30, -1.75).
  for (const std::string& first : {nc("o3", "x1"), fr("o2", "x2"), nd("o2", "x1", "a")})
    CHECK(load(doc("regression", y, ty, first + fr("o1", "y"))).evaluate(at).as_double() == 2.5);
  // An unknown field, and a FieldRef of a DerivedField reading x1 (the TD's,
  // the model's LocalTransformations'): left out.
  CHECK(load(doc("regression", y, ty, fr("o2", "zz") + fr("o1", "y"))).evaluate(at).as_double() == 2.5);
  const std::string td_x1 =
      R"(<TransformationDictionary><DerivedField name="d" optype="continuous" dataType="double"><FieldRef field="x1"/></DerivedField></TransformationDictionary>)";
  {
    std::string d = doc("regression", y, ty, fr("o2", "d") + fr("o1", "y"));
    d.replace(d.find("<NeuralNetwork"), 0, td_x1 + "\n");
    CHECK(load(d).evaluate(at).as_double() == 2.5);
  }
  const std::string lt = [](const char* expression) {
    return std::string(R"(<LocalTransformations><DerivedField name="d" optype="continuous" dataType="double">)") +
           expression + "</DerivedField></LocalTransformations>\n";
  }(R"(<NormContinuous field="x1"><LinearNorm orig="0" norm="0"/><LinearNorm orig="10" norm="1"/></NormContinuous>)");
  CHECK(load(doc("regression", y, ty, fr("o2", "d") + fr("o1", "y"), lt)).evaluate(at).as_double() == 2.5);
  // A chain of aliases to y decodes y, as before (o1 read as is).
  const std::string lt_y =
      R"(<LocalTransformations><DerivedField name="d" optype="continuous" dataType="double"><FieldRef field="y"/></DerivedField><DerivedField name="e" optype="continuous" dataType="double"><FieldRef field="d"/></DerivedField></LocalTransformations>)";
  CHECK(load(doc("regression", y, ty, fr("o1", "d"), lt_y)).evaluate(at).as_double() == 2.5);
  CHECK(load(doc("regression", y, ty, fr("o1", "e"), lt_y)).evaluate(at).as_double() == 2.5);
  // Every output of an input: y has no prediction (D95 (b), W-NEURAL-TARGET-NO-OUTPUT).
  CHECK(load(doc("regression", y, ty, nc("o3", "x1"))).evaluate(at).empty());
  // Without a target MiningField every output stays the target's (D95 (a)):
  // the first, 10 o3.
  CHECK(load(doc("regression", y, "", nc("o3", "x1") + fr("o1", "y"))).evaluate(at).as_double() == 30.0);
  // Two regression targets, an output of x1 first: y1 o1's (it was 30), y2 o2's.
  {
    const std::string y12 = R"(<DataField name="y1" optype="continuous" dataType="double"/><DataField name="y2" optype="continuous" dataType="double"/>)";
    const std::string t12 = R"(<MiningField name="y1" usageType="target"/><MiningField name="y2" usageType="target"/>)";
    const auto result = load(doc("regression", y12, t12, nc("o3", "x1") + fr("o2", "y2") + fr("o1", "y1"))).evaluate(at);
    CHECK(result.as_double() == 2.5);
    CHECK(result.target("y2").as_double() == -1.75);
    // Every output of an input: neither has a prediction.
    const auto none = load(doc("regression", y12, t12, nc("o3", "x1") + fr("o2", "x2"))).evaluate(at);
    CHECK(none.empty() && none.target("y2").empty());
  }
  // Classification: a NormContinuous or FieldRef output of x1 is no class
  // (it was a class named "y", the prediction at (1, 2): o3 = 3 > o1).
  {
    const std::string cy =
        R"(<DataField name="y" optype="categorical" dataType="string"><Value value="a"/><Value value="b"/></DataField>)";
    for (const std::string& other : {nc("o3", "x1"), fr("o3", "x1")}) {
      const auto result = load(doc("classification", cy, ty, other + nd("o1", "y", "a") + nd("o2", "y", "b"))).evaluate(at);
      CHECK(result.as_string() == "a");
      CHECK(result.distribution().size() == 2);
    }
    // One categorical and one continuous target, an output of x1 beside
    // y1's: y1 a (it was "y1"); y2 has no output (no prediction).
    const std::string fields = cy.substr(0, cy.find("name=\"y\"")) + "name=\"y1\"" +
                               cy.substr(cy.find("name=\"y\"") + 8) +
                               R"(<DataField name="y2" optype="continuous" dataType="double"/>)";
    const std::string targets = R"(<MiningField name="y1" usageType="target"/><MiningField name="y2" usageType="target"/>)";
    const auto mixed = load(doc("classification", fields, targets, nd("o1", "y1", "a") + nd("o2", "y1", "b") + nc("o3", "x1"))).evaluate(at);
    CHECK(mixed.as_string() == "a");
    CHECK(mixed.target("y2").empty());
    // A FieldRef of a DerivedField aliasing the second target y2 decodes y2
    // (D118); in a classification network that is no NormDiscrete, so y2 is
    // not predicted (W-NEURAL-TARGET-UNEXPOSED, D95 (c)), by the same reading
    // (bind::neural_output_reads) in the binder's check.
    {
      const std::string cats = R"(<DataField name="y1" optype="categorical" dataType="string"><Value value="a"/><Value value="b"/></DataField><DataField name="y2" optype="categorical" dataType="string"><Value value="a"/></DataField>)";
      const std::string alias =
          R"(<LocalTransformations><DerivedField name="d" optype="categorical" dataType="string"><FieldRef field="y2"/></DerivedField></LocalTransformations>)";
      const auto chained =
          load(doc("classification", cats, targets, nd("o1", "y1", "a") + nd("o2", "y1", "b") + fr("o3", "d"), alias)).evaluate(at);
      CHECK(chained.as_string() == "a");
      CHECK(chained.target("y2").empty());
    }
    // A regression network, y1 continuous and y2 categorical: y1 o1's (it was 30).
    const std::string rfields = R"(<DataField name="y1" optype="continuous" dataType="double"/><DataField name="y2" optype="categorical" dataType="string"><Value value="a"/></DataField>)";
    CHECK(load(doc("regression", rfields, targets, nc("o3", "x1") + fr("o1", "y1") + nd("o2", "y2", "a"))).evaluate(at).as_double() == 2.5);
  }

  // (32c) B147: radialBasis over its own Cons. Layer 1: h1 = 2 x1 + 0.5,
  // h2 = -x2 + 0.25; r reads h1 only (altitude 2, width 1.5, f 1): Z = (h1 -
  // 1)^2 / 4.5 (it added h2^2).
  const auto rbf = [&](const std::string& cons, const std::string& more = "") {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
<DataDictionary><DataField name="x1" optype="continuous" dataType="double"/><DataField name="x2" optype="continuous" dataType="double"/>)" +
           y + R"(</DataDictionary>
<NeuralNetwork functionName="regression" activationFunction="identity">
<MiningSchema><MiningField name="x1"/><MiningField name="x2"/>)" + ty + R"(</MiningSchema>
<NeuralInputs><NeuralInput id="i1"><DerivedField optype="continuous" dataType="double"><FieldRef field="x1"/></DerivedField></NeuralInput><NeuralInput id="i2"><DerivedField optype="continuous" dataType="double"><FieldRef field="x2"/></DerivedField></NeuralInput></NeuralInputs>
<NeuralLayer><Neuron id="h1" bias="0.5"><Con from="i1" weight="2"/></Neuron><Neuron id="h2" bias="0.25"><Con from="i2" weight="-1"/></Neuron></NeuralLayer>
<NeuralLayer activationFunction="radialBasis" altitude="2"><Neuron id="r" width="1.5">)" + cons + "</Neuron>" + more +
           R"(</NeuralLayer>
<NeuralOutputs><NeuralOutput outputNeuron="r"><DerivedField optype="continuous" dataType="double"><FieldRef field="y"/></DerivedField></NeuralOutput></NeuralOutputs></NeuralNetwork></PMML>)";
  };
  const auto near_rel = [](double a, double b) { return std::abs(a - b) <= 1e-14 * std::abs(b); };
  CHECK(near_rel(load(rbf(R"(<Con from="h1" weight="1"/>)")).evaluate(at).as_double(),
                 2 * std::exp(-(1.5 * 1.5) / 4.5)));
  // With a Con from the input i2 too (f 2): Z = ((h1 - 1)^2 + (x2 - 2)^2) / 4.5.
  CHECK(near_rel(load(rbf(R"(<Con from="h1" weight="1"/><Con from="i2" weight="2"/>)")).evaluate(at).as_double(),
                 4 * std::exp(-(1.5 * 1.5) / 4.5)));
  CHECK(near_rel(load(rbf(R"(<Con from="i2" weight="3"/><Con from="h1" weight="1"/>)")).evaluate(at).as_double(),
                 4 * std::exp(-(1.5 * 1.5 + 1.0) / 4.5)));
  // A neuron with only a skip Con, and one with none (Z 0, f 0: 1) beside a
  // full one in its layer (the full one sums as before).
  CHECK(near_rel(load(rbf(R"(<Con from="i1" weight="3"/>)")).evaluate(at).as_double(), 2 * std::exp(-4.0 / 4.5)));
  CHECK(load(rbf("", R"(<Neuron id="f" width="1"><Con from="h1" weight="0"/><Con from="h2" weight="0"/></Neuron>)")).evaluate(at).as_double() == 1.0);
  // Every node of the previous level: as before P6.66 (h2 at its centre 0).
  CHECK(near_rel(load(rbf(R"(<Con from="h1" weight="1"/><Con from="h2" weight="0"/>)")).evaluate(at).as_double(),
                 4 * std::exp(-(1.5 * 1.5 + 1.75 * 1.75) / 4.5)));
}

// Design item P6.68 (decision (33); D118 amended, B149, B150). (33a): the
// field of a NeuralOutput's NormContinuous or NormDiscrete is followed
// through FieldRef aliases of DerivedFields as a FieldRef output's is
// (bind::neural_output_reads), so `NormContinuous field="d"` over d =
// FieldRef y decodes y (P6.67 left it out: no prediction; cc4e198 decoded
// it). (33b): every NormContinuous of the chain is inverted, the output's own
// first (NeuralNetwork.html: "the scoring procedure must apply the inverse of
// the normalization in order to map the neuron activation to a value in the
// original domain"); before P6.68 a FieldRef of d = NormContinuous of y gave
// the activation. (33c): a linear-sum Neuron is summed over its own Cons
// (NeuralNetwork.html: "Z = Sum( W_i * output(i) ) + bias", "W_i representing
// the weight on the connection from neuron i"), so a node it has no Con from
// with an infinite activation no longer gives 0 * inf = NaN. Scores
// hand-computed from the spec, JPMML 1.7.7 alike where it loads the document
// (probes p6ze/p6_68_neural_alias_norm_linear_cons).
static void neural_alias_norm_linear_cons() {
  // Over x1, x2 (i1, i2): o1 = 2 x1 + 0.5, o2 = -x2 + 0.25, o3 = x1 + x2.
  const auto doc = [](const std::string& function, const std::string& fields, const std::string& targets,
                      const std::string& outputs, const std::string& local = "") {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
<DataDictionary><DataField name="x1" optype="continuous" dataType="double"/><DataField name="x2" optype="continuous" dataType="double"/>)" +
           fields + R"(</DataDictionary>
<NeuralNetwork functionName=")" + function + R"(" activationFunction="identity">
<MiningSchema><MiningField name="x1"/><MiningField name="x2"/>)" + targets + "</MiningSchema>\n" +
           (local.empty() ? std::string() : "<LocalTransformations>" + local + "</LocalTransformations>\n") +
           R"(<NeuralInputs><NeuralInput id="i1"><DerivedField optype="continuous" dataType="double"><FieldRef field="x1"/></DerivedField></NeuralInput><NeuralInput id="i2"><DerivedField optype="continuous" dataType="double"><FieldRef field="x2"/></DerivedField></NeuralInput></NeuralInputs>
<NeuralLayer><Neuron id="o1" bias="0.5"><Con from="i1" weight="2"/></Neuron><Neuron id="o2" bias="0.25"><Con from="i2" weight="-1"/></Neuron><Neuron id="o3"><Con from="i1" weight="1"/><Con from="i2" weight="1"/></Neuron></NeuralLayer>
<NeuralOutputs>)" + outputs + R"(</NeuralOutputs></NeuralNetwork></PMML>)";
  };
  const auto out = [](const char* neuron, const std::string& expression, const char* type = "continuous") {
    return std::string(R"(<NeuralOutput outputNeuron=")") + neuron + R"("><DerivedField optype=")" + type +
           R"(" dataType=")" + (std::string(type) == "continuous" ? "double" : "string") + R"(">)" + expression +
           "</DerivedField></NeuralOutput>";
  };
  const auto fr = [](const char* field) { return std::string(R"(<FieldRef field=")") + field + R"("/>)"; };
  // y = 10 a (the output's own), y = 20 a (a DerivedField's).
  const auto nc = [](const char* field, const char* orig = "10") {
    return std::string(R"(<NormContinuous field=")") + field + R"("><LinearNorm orig="0" norm="0"/><LinearNorm orig=")" +
           orig + R"(" norm="1"/></NormContinuous>)";
  };
  const auto nd = [](const char* field, const char* value) {
    return std::string(R"(<NormDiscrete field=")") + field + R"(" value=")" + value + R"("/>)";
  };
  const auto derived = [](const char* name, const std::string& expression, const char* type = "continuous") {
    return std::string(R"(<DerivedField name=")") + name + R"(" optype=")" + type + R"(" dataType=")" +
           (std::string(type) == "continuous" ? "double" : "string") + R"(">)" + expression + "</DerivedField>";
  };
  const std::string y = R"(<DataField name="y" optype="continuous" dataType="double"/>)";
  const std::string ty = R"(<MiningField name="y" usageType="target"/>)";
  const cpmml::Input at{{"x1", "1"}, {"x2", "2"}};  // o1 2.5, o2 -1.75, o3 3

  // (33a) A NormContinuous of an alias d of y decodes y: 10 o1 (P6.67: none).
  CHECK(load(doc("regression", y, ty, out("o1", nc("d")), derived("d", fr("y")))).evaluate(at).as_double() == 25.0);
  {
    std::string td = doc("regression", y, ty, out("o1", nc("d")));
    td.replace(td.find("<NeuralNetwork"), 0,
               "<TransformationDictionary>" + derived("d", fr("y")) + "</TransformationDictionary>\n");
    CHECK(load(td).evaluate(at).as_double() == 25.0);
  }
  CHECK(load(doc("regression", y, ty, out("o1", nc("e")), derived("d", fr("y")) + derived("e", fr("d"))))
            .evaluate(at)
            .as_double() == 25.0);
  // Of an alias of x1: left out (W-NEURAL-OUTPUT-UNUSED), y is o1's.
  CHECK(load(doc("regression", y, ty, out("o2", nc("d")) + out("o1", fr("y")), derived("d", fr("x1"))))
            .evaluate(at)
            .as_double() == 2.5);
  {
    // A NormDiscrete of an alias of y is a class of y (P6.67: left out), of
    // one of x1 none; beside y's own output of that class, y's class twice.
    const std::string cy =
        R"(<DataField name="y" optype="categorical" dataType="string"><Value value="a"/><Value value="b"/></DataField>)";
    const auto result = load(doc("classification", cy, ty, out("o1", nd("d", "a"), "categorical") + out("o2", nd("y", "b"), "categorical"),
                                 derived("d", fr("y"), "categorical")))
                            .evaluate(at);
    CHECK(result.as_string() == "a");
    CHECK(result.distribution().size() == 2 && result.distribution().at("a") == 2.5);
    CHECK(load(doc("classification", cy, ty, out("o1", nd("d", "a"), "categorical") + out("o2", nd("y", "b"), "categorical"),
                   derived("d", fr("x1"), "categorical")))
              .evaluate(at)
              .as_string() == "b");
    CHECK(load_error(doc("classification", cy, ty, out("o1", nd("d", "a"), "categorical") + out("o2", nd("y", "a"), "categorical"),
                         derived("d", fr("y"), "categorical")))
              .rfind("E-KEY-DUPLICATE: NeuralNetwork: NeuralOutputs of field \"y\" 1 and 2 name class \"a\" twice", 0) == 0);
  }

  // (33b) B149: a FieldRef of d = NormContinuous of y is inverted, 20 o1 (it
  // was o1, 2.5), through aliases on either side of the normalization too.
  CHECK(load(doc("regression", y, ty, out("o1", fr("d")), derived("d", nc("y", "20")))).evaluate(at).as_double() == 50.0);
  CHECK(load(doc("regression", y, ty, out("o1", fr("d")), derived("e", nc("y", "20")) + derived("d", fr("e"))))
            .evaluate(at)
            .as_double() == 50.0);
  CHECK(load(doc("regression", y, ty, out("o1", fr("d")), derived("e", fr("y")) + derived("d", nc("e", "20"))))
            .evaluate(at)
            .as_double() == 50.0);
  // The output's own NormContinuous over d = NormContinuous of y: its inverse
  // first (d = 10 o1 = 25), then d's (y = 20 d).
  CHECK(load(doc("regression", y, ty, out("o1", nc("d")), derived("d", nc("y", "20")))).evaluate(at).as_double() == 500.0);
  // Outside the norm range the inverse extrapolates, as the output's own
  // (JPMML 1.7.7: NotImplementedException, D119): o2 = -1.75, 20 o2.
  CHECK(load(doc("regression", y, ty, out("o2", fr("d")), derived("d", nc("y", "20")))).evaluate(at).as_double() == -35.0);
  // A second target through d = NormContinuous of y2.
  {
    const std::string y12 = R"(<DataField name="y1" optype="continuous" dataType="double"/><DataField name="y2" optype="continuous" dataType="double"/>)";
    const std::string t12 = R"(<MiningField name="y1" usageType="target"/><MiningField name="y2" usageType="target"/>)";
    const auto result =
        load(doc("regression", y12, t12, out("o1", fr("y1")) + out("o2", fr("d")), derived("d", nc("y2", "20")))).evaluate(at);
    CHECK(result.as_double() == 2.5);
    CHECK(result.target("y2").as_double() == -35.0);
  }

  // (33c) B150: h1 = 10 x1, h2 = -x2 + 0.25; o = 2 h2 + 1 reads h2 only.
  const auto net = [&](const std::string& o, const std::string& function = "regression",
                       const std::string& outputs = "") {
    const std::string cy =
        R"(<DataField name="y" optype="categorical" dataType="string"><Value value="a"/><Value value="b"/></DataField>)";
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
<DataDictionary><DataField name="x1" optype="continuous" dataType="double"/><DataField name="x2" optype="continuous" dataType="double"/>)" +
           (function == "regression" ? y : cy) + R"(</DataDictionary>
<NeuralNetwork functionName=")" + function + R"(" activationFunction="identity">
<MiningSchema><MiningField name="x1"/><MiningField name="x2"/>)" + ty + R"(</MiningSchema>
<NeuralInputs><NeuralInput id="i1"><DerivedField optype="continuous" dataType="double"><FieldRef field="x1"/></DerivedField></NeuralInput><NeuralInput id="i2"><DerivedField optype="continuous" dataType="double"><FieldRef field="x2"/></DerivedField></NeuralInput></NeuralInputs>
<NeuralLayer><Neuron id="h1" bias="0"><Con from="i1" weight="10"/></Neuron><Neuron id="h2" bias="0.25"><Con from="i2" weight="-1"/></Neuron></NeuralLayer>
)" + o + "\n<NeuralOutputs>" +
           (outputs.empty() ? out("o", fr("y")) : outputs) + "</NeuralOutputs></NeuralNetwork></PMML>";
  };
  const std::string o_h2 = R"(<NeuralLayer><Neuron id="o" bias="1"><Con from="h2" weight="2"/></Neuron></NeuralLayer>)";
  const cpmml::Input huge{{"x1", "1e308"}, {"x2", "2"}};  // h1 = inf
  const cpmml::Model lin = load(net(o_h2));
  CHECK(lin.evaluate(huge).as_double() == -2.5);  // it was NaN
  CHECK(lin.evaluate({{"x1", "-1e308"}, {"x2", "0.5"}}).as_double() == 0.5);
  CHECK(lin.evaluate({{"x1", "INF"}, {"x2", "2"}}).as_double() == -2.5);
  CHECK(lin.evaluate({{"x1", "NaN"}, {"x2", "2"}}).as_double() == -2.5);
  CHECK(lin.evaluate(at).as_double() == -2.5);  // finite: the matrix path, as before
  // A Con from h1 counts its activation: inf, and 0 * inf = NaN for a Con of weight 0.
  CHECK(std::isinf(load(net(R"(<NeuralLayer><Neuron id="o" bias="1"><Con from="h1" weight="1"/><Con from="h2" weight="2"/></Neuron></NeuralLayer>)"))
                       .evaluate(huge)
                       .as_double()));
  CHECK(std::isnan(load(net(R"(<NeuralLayer><Neuron id="o" bias="1"><Con from="h1" weight="0"/><Con from="h2" weight="2"/></Neuron></NeuralLayer>)"))
                       .evaluate(huge)
                       .as_double()));
  // A skip Con from i2 as well: 0.5 x2 + 2 h2 + 1 = -1.5.
  CHECK(load(net(R"(<NeuralLayer><Neuron id="o" bias="1"><Con from="i2" weight="0.5"/><Con from="h2" weight="2"/></Neuron></NeuralLayer>)"))
            .evaluate(huge)
            .as_double() == -1.5);
  // A neuron with only a skip Con, and one without Cons (its bias), beside a full one.
  {
    const auto r = load(net(R"(<NeuralLayer><Neuron id="o" bias="1"><Con from="i2" weight="3"/></Neuron><Neuron id="p" bias="-4"/><Neuron id="f"><Con from="h1" weight="1"/><Con from="h2" weight="1"/></Neuron></NeuralLayer>)",
                            "regression", out("o", fr("y"))))
                       .evaluate(huge);
    CHECK(r.as_double() == 7.0);
  }
  // Classification, softmax over oa = 2 h2 + 1, ob = -h2: b (it was a, over NaN).
  {
    const auto r = load(net(R"(<NeuralLayer normalizationMethod="softmax"><Neuron id="oa" bias="1"><Con from="h2" weight="2"/></Neuron><Neuron id="ob" bias="0"><Con from="h2" weight="-1"/></Neuron></NeuralLayer>)",
                            "classification",
                            out("oa", nd("y", "a"), "categorical") + out("ob", nd("y", "b"), "categorical")))
                       .evaluate(huge);
    CHECK(r.as_string() == "b");
    const double ea = std::exp(-2.5 - 1.75), eb = 1.0;  // shifted by the largest, 1.75
    CHECK(std::abs(r.distribution().at("b") - eb / (ea + eb)) <= 1e-15);
  }
}

// Design item P6.69 (decision (34b), B151): the inverse of a NeuralOutput's
// NormContinuous takes the segment whose norm interval holds the activation
// whether the norm values ascend or descend (Transformations.html sorts the
// LinearNorms by orig only: "Within NormContinous the elements LinearNorm
// must be strictly sorted by ascending value of orig"; NeuralNetwork.html:
// "the scoring procedure must apply the inverse of the normalization in
// order to map the neuron activation to a value in the original domain"),
// extrapolated from the nearest segment outside the norm range (D119); norm
// values that rise and fall (or hold a NaN) have no inverse:
// E-NEURAL-NORM-NOT-MONOTONE. Before P6.69 three or more descending norm
// values took the wrong segment. Scores hand-computed from the spec (JPMML
// 1.7.7 throws NotImplementedException for every descending one, D119;
// probes p6zf/p6_69_neural_invert_descending/probe).
static void neural_invert_descending() {
  // o1 = x1, the activation; y the target, d a TransformationDictionary field.
  const auto doc = [](const std::string& output, const std::string& td = "", const char* function = "regression") {
    const bool cls = std::string(function) == "classification";
    return std::string(R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
<DataDictionary><DataField name="x1" optype="continuous" dataType="double"/>)") +
           (cls ? R"(<DataField name="y" optype="categorical" dataType="string"><Value value="a"/><Value value="b"/></DataField>)"
                : R"(<DataField name="y" optype="continuous" dataType="double"/>)") +
           "</DataDictionary>\n" +
           (td.empty() ? std::string() : "<TransformationDictionary>" + td + "</TransformationDictionary>\n") +
           R"(<NeuralNetwork functionName=")" + function + R"(" activationFunction="identity">
<MiningSchema><MiningField name="x1"/><MiningField name="y" usageType="target"/></MiningSchema>
<NeuralInputs><NeuralInput id="i1"><DerivedField optype="continuous" dataType="double"><FieldRef field="x1"/></DerivedField></NeuralInput></NeuralInputs>
<NeuralLayer><Neuron id="o1" bias="0"><Con from="i1" weight="1"/></Neuron><Neuron id="o2" bias="0"><Con from="i1" weight="2"/></Neuron></NeuralLayer>
<NeuralOutputs>)" + output + "</NeuralOutputs></NeuralNetwork></PMML>";
  };
  // A NormContinuous of `field` over the (orig, norm) points.
  const auto nc = [](const char* field, const std::vector<std::pair<const char*, const char*>>& points) {
    std::string s = std::string(R"(<NormContinuous field=")") + field + R"(">)";
    for (const auto& [orig, norm] : points) s += std::string(R"(<LinearNorm orig=")") + orig + R"(" norm=")" + norm + R"("/>)";
    return s + "</NormContinuous>";
  };
  const auto out = [](const char* neuron, const std::string& expression) {
    return std::string(R"(<NeuralOutput outputNeuron=")") + neuron +
           R"("><DerivedField optype="continuous" dataType="double">)" + expression + "</DerivedField></NeuralOutput>";
  };
  const auto at = [](const cpmml::Model& m, const char* x1) { return m.evaluate({{"x1", x1}}).as_double(); };
  const std::vector<std::pair<const char*, const char*>> desc3{{"0", "2"}, {"20", "1"}, {"30", "0"}};

  // The output's own NormContinuous, (0, 2), (20, 1), (30, 0): 20 (2 - a) up
  // to a = 1, then 20 + 10 (1 - a) (before P6.69: 15 at 1.5, 30 at 0.5).
  {
    const cpmml::Model m = load(doc(out("o1", nc("y", desc3))));
    CHECK(at(m, "3") == -20.0);  // extrapolated from (0, 2), (20, 1)
    CHECK(at(m, "2") == 0.0);    // at the first norm point
    CHECK(at(m, "1.5") == 10.0);
    CHECK(at(m, "1") == 20.0);  // at an inner norm point: its orig
    CHECK(at(m, "0.5") == 25.0);
    CHECK(at(m, "0") == 30.0);    // at the last norm point
    CHECK(at(m, "-1") == 40.0);   // extrapolated from (20, 1), (30, 0)
    CHECK(at(m, "INF") == -std::numeric_limits<double>::infinity());
    CHECK(at(m, "-INF") == std::numeric_limits<double>::infinity());
  }
  // Through a DerivedField d = NormContinuous of y (B149's path), four points.
  {
    const cpmml::Model m = load(doc(out("o1", R"(<FieldRef field="d"/>)"),
                                    R"(<DerivedField name="d" optype="continuous" dataType="double">)" +
                                        nc("y", {{"-10", "4"}, {"0", "2"}, {"5", "1"}, {"25", "-1"}}) + "</DerivedField>"));
    CHECK(at(m, "5") == -15.0);
    CHECK(at(m, "4") == -10.0);
    CHECK(at(m, "3") == -5.0);
    CHECK(at(m, "2") == 0.0);
    CHECK(at(m, "1.5") == 2.5);
    CHECK(at(m, "1") == 5.0);
    CHECK(at(m, "0") == 15.0);
    CHECK(at(m, "-1") == 25.0);
    CHECK(at(m, "-2") == 35.0);
  }
  // The output's own over d's, both descending: d = 2 - a of o2 = 2 x1, then d's inverse.
  {
    const cpmml::Model m = load(doc(out("o2", nc("d", {{"0", "2"}, {"1", "1"}, {"2", "0"}})),
                                    R"(<DerivedField name="d" optype="continuous" dataType="double">)" + nc("y", desc3) +
                                        "</DerivedField>"));
    CHECK(at(m, "0.75") == 25.0);  // o2 1.5: d = 0.5, y = 20 + 10 (1 - 0.5)
    CHECK(at(m, "0.25") == 10.0);  // o2 0.5: d = 1.5, y = 20 (2 - 1.5)
  }
  // Two descending points (already right before P6.69): 10 (1 - a).
  {
    const cpmml::Model m = load(doc(out("o1", nc("y", {{"0", "1"}, {"10", "0"}}))));
    CHECK(at(m, "2") == -10.0);
    CHECK(at(m, "0.5") == 5.0);
    CHECK(at(m, "-1") == 20.0);
  }
  // Ascending, unchanged: at a norm point its orig.
  {
    const cpmml::Model m = load(doc(out("o1", nc("y", {{"0", "0"}, {"20", "1"}, {"30", "2"}}))));
    CHECK(at(m, "1") == 20.0);
    CHECK(at(m, "1.5") == 25.0);
    CHECK(at(m, "3") == 40.0);
    CHECK(at(m, "-1") == -20.0);
  }
  // A flat piece (two equal norm values): the activation at it maps to the
  // later point's orig, ascending as before P6.69 and descending alike.
  CHECK(at(load(doc(out("o1", nc("y", {{"0", "0"}, {"10", "1"}, {"20", "1"}, {"30", "2"}})))), "1") == 20.0);
  CHECK(at(load(doc(out("o1", nc("y", {{"0", "2"}, {"10", "1"}, {"20", "1"}, {"30", "0"}})))), "1") == 20.0);

  // Norm values that rise and fall: a load error naming the NormContinuous's field.
  const std::vector<std::pair<const char*, const char*>> rises{{"0", "0"}, {"20", "2"}, {"30", "1"}};
  CHECK(load_error(doc(out("o1", nc("y", rises)))) ==
        "E-NEURAL-NORM-NOT-MONOTONE: NeuralNetwork: outputNeuron \"o1\" is denormalized by the inverse of the "
        "NormContinuous of field \"y\", whose LinearNorm norm values (0, 2, 1) neither ascend nor descend: two of its "
        "segments map onto one activation, so its inverse is no function (NeuralNetwork.html: \"the scoring procedure "
        "must apply the inverse of the normalization in order to map the neuron activation to a value in the "
        "original domain\"; P6.69, B151)");
  CHECK(load_error(doc(out("o1", R"(<FieldRef field="d"/>)"),
                       R"(<DerivedField name="d" optype="continuous" dataType="double">)" + nc("y", rises) + "</DerivedField>"))
            .rfind("E-NEURAL-NORM-NOT-MONOTONE: NeuralNetwork: outputNeuron \"o1\"", 0) == 0);
  // The second inverse of a chain (the output's own ascending, d's rising and falling).
  CHECK(load_error(doc(out("o1", nc("d", {{"0", "0"}, {"1", "1"}})),
                       R"(<DerivedField name="d" optype="continuous" dataType="double">)" + nc("y", rises) + "</DerivedField>"))
            .rfind("E-NEURAL-NORM-NOT-MONOTONE: NeuralNetwork: outputNeuron \"o1\" is denormalized by the inverse of the "
                   "NormContinuous of field \"y\", whose LinearNorm norm values (0, 2, 1)", 0) == 0);
  CHECK(contains(load_error(doc(out("o1", nc("y", {{"0", "0"}, {"10", "NaN"}, {"20", "2"}})))),
                 "whose LinearNorm norm values (0, NaN, 2) hold a NaN, which has no order: its inverse is no function"));
  // A NormContinuous output of a classification network (D95 (d)) alike.
  CHECK(load_error(doc(out("o1", nc("y", rises)), "", "classification")).rfind("E-NEURAL-NORM-NOT-MONOTONE: ", 0) == 0);
  // An output the network does not invert (its field is no target: W-NEURAL-OUTPUT-UNUSED) still loads.
  CHECK(at(load(doc(out("o1", nc("x1", rises)) + out("o2", R"(<FieldRef field="y"/>)"))), "1") == 2.0);
  // A NormContinuous no output inverts (an input's) is not this rule's.
  CHECK(at(load(doc(out("o1", R"(<FieldRef field="y"/>)"),
                    R"(<DerivedField name="d" optype="continuous" dataType="double">)" + nc("x1", rises) + "</DerivedField>")),
           "1") == 1.0);
}

// Design item P6.65 (decision (30a)): one place per value in an ordinal
// field's order. DataDictionary.html: "For ordinal fields, if a sequence of
// Value elements is given, the sequence defines the ascending order on the
// respective field". A value its valid Values list twice would lose its later
// place (the order ranks the first; JPMML 1.7.7 alike, D114), so it is
// E-KEY-DUPLICATE, the binder's report's message too (bind::OnePlacePerValue,
// bind::ordinal_order_repeat; test/bind_report.cc p6.65-*): a DataField of
// optype ordinal at its declaration, any other declaration read as ordinal (a
// DataField a MiningField reads as ordinal, an ordinal DerivedField) where an
// ordering builds its order. One value by the field's type, a string as
// written (OnePropertyPerValue's identity). A non-ordinal field's repeat, an
// invalid or missing Value twice, and an order no ordering uses load.
static void ordinal_value_places() {
  // A TreeModel predicting "gt" when `predicate` holds, over the DataField o.
  const auto doc = [](const std::string& df, const std::string& predicate, const std::string& mining_optype = "",
                      const std::string& local = "") {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>)" +
           df + R"(<DataField name="y" optype="categorical" dataType="string"><Value value="gt"/><Value value="no"/></DataField></DataDictionary>
  <TreeModel modelName="t" functionName="classification">
    <MiningSchema><MiningField name="o")" +
           (mining_optype.empty() ? "" : " optype=\"" + mining_optype + "\"") +
           R"(/><MiningField name="y" usageType="target"/></MiningSchema>)" + local + R"(
    <Node score="no"><True/><Node score="gt">)" +
           predicate + R"(</Node><Node score="no"><True/></Node></Node>
  </TreeModel>
</PMML>)";
  };
  const auto df = [](const std::string& type, const std::string& optype, const std::vector<std::string>& values,
                     const std::string& extra = "") {
    std::string s = "<DataField name=\"o\" optype=\"" + optype + "\" dataType=\"" + type + "\">";
    for (const auto& v : values) s += "<Value value=\"" + v + "\"/>";
    return s + extra + "</DataField>";
  };
  const auto gt = [](const std::string& value) {
    return "<SimplePredicate field=\"o\" operator=\"greaterThan\" value=\"" + value + "\"/>";
  };
  const std::string eq = "<SimplePredicate field=\"o\" operator=\"equal\" value=\"a\"/>";
  const std::string basis =
      ", which keeps the first place and would lose the later one (DataDictionary.html: \"For ordinal fields, if a "
      "sequence of Value elements is given, the sequence defines the ascending order on the respective field\"; one "
      "place per value: P6.65, decision (30a))";
  const auto twice = [&](const std::string& who, std::size_t i, std::size_t j, const std::string& first,
                         const std::string& second) {
    return "E-KEY-DUPLICATE: " + who + ": Values " + std::to_string(i) + " and " + std::to_string(j) +
           " name value \"" + first + "\" twice in its ordinal order" +
           (first == second ? std::string() : " (written \"" + first + "\" and \"" + second + "\")") + basis;
  };
  const std::string o = "DataField \"o\"";
  // An ordinal DataField, at its declaration (no ordering needed).
  CHECK(load_error(doc(df("string", "ordinal", {"a", "b", "a"}), gt("a"))) == twice(o, 1, 3, "a", "a"));
  CHECK(load_error(doc(df("string", "ordinal", {"b", "a", "b"}), eq)) == twice(o, 1, 3, "b", "b"));
  CHECK(load_error(doc(df("string", "ordinal", {"b", "a", "b"}), eq, "categorical")) == twice(o, 1, 3, "b", "b"));
  CHECK(load_error(doc(df("string", "ordinal", {"b ", "a", "b "}), gt("a"))) == twice(o, 1, 3, "b ", "b "));
  CHECK(load_error(doc(df("integer", "ordinal", {"2", "1", "2.0"}), gt("1"))) == twice(o, 1, 3, "2", "2.0"));
  CHECK(load_error(doc(df("double", "ordinal", {"0", "1", "-0"}), gt("1"))) == twice(o, 1, 3, "0", "-0"));
  CHECK(load_error(doc(df("double", "ordinal", {"NaN", "1", " NaN "}), gt("1"))) ==
        twice(o, 1, 3, "NaN", " NaN "));
  CHECK(load_error(doc(df("double", "ordinal", {"1", "1e0"}), gt("1"))) == twice(o, 1, 2, "1", "1e0"));
  CHECK(load_error(doc(df("float", "ordinal", {"0.1", "0.100000001"}), gt("0.1"))) ==
        twice(o, 1, 2, "0.1", "0.100000001"));
  CHECK(load_error(doc(df("boolean", "ordinal", {"true", "false", "1"}), gt("false"))) ==
        twice(o, 1, 3, "true", "1"));
  // The first pair only; positions count every Value.
  CHECK(load_error(doc(df("string", "ordinal", {"c"}, "<Value value=\"?\" property=\"missing\"/><Value value=\"b\"/>"
                                                      "<Value value=\"b\"/><Value value=\"c\"/>"),
                       gt("b"))) == twice(o, 3, 4, "b", "b"));
  // Two values, or no place lost: these load.
  CHECK(loads(doc(df("string", "ordinal", {"b", "a", "b "}), gt("a"))));       // two texts (P6.6b)
  CHECK(loads(doc(df("float", "ordinal", {"0.1", "0.1000001"}), gt("0.1"))));  // two floats
  CHECK(loads(doc(df("string", "ordinal", {"b", "a"},
                     "<Value value=\"z\" property=\"invalid\"/><Value value=\"z\" property=\"invalid\"/>"
                     "<Value value=\"?\" property=\"missing\"/><Value value=\"?\" property=\"missing\"/>"),
                  gt("a"))));
  CHECK(loads(doc(df("string", "categorical", {"b", "a", "b"}), eq)));  // not ordinal: nothing lost
  // A DataField read as ordinal by a MiningField, where an ordering builds
  // its order; equality builds none.
  CHECK(load_error(doc(df("string", "categorical", {"b", "a", "b"}), gt("a"), "ordinal")) ==
        twice("DataField \"o\", which TreeModel \"t\" reads as ordinal", 1, 3, "b", "b"));
  CHECK(loads(doc(df("string", "categorical", {"b", "a", "b"}), eq, "ordinal")));
  {
    // A segment's MiningField without optype reads its parent's ordinal: the
    // model named is the one whose MiningField writes optype="ordinal".
    std::string seg = doc(df("string", "categorical", {"b", "a", "b"}), gt("a"));
    const std::size_t from = seg.find("  <TreeModel");
    const std::size_t to = seg.find("</PMML>");
    seg = seg.substr(0, from) +
          "  <MiningModel modelName=\"mm\" functionName=\"classification\"><MiningSchema><MiningField name=\"o\" "
          "optype=\"ordinal\"/><MiningField name=\"y\" usageType=\"target\"/></MiningSchema>"
          "<Segmentation multipleModelMethod=\"selectFirst\"><Segment id=\"s1\"><True/>" +
          seg.substr(from, to - from) + "</Segment></Segmentation></MiningModel>\n</PMML>";
    CHECK(load_error(seg) == twice("DataField \"o\", which MiningModel \"mm\" reads as ordinal", 1, 3, "b", "b"));
  }
  // An ordinal DerivedField's Values, ordered by an Apply.
  const std::string local =
      "<LocalTransformations><DerivedField name=\"k\" optype=\"ordinal\" dataType=\"string\"><Value value=\"b\"/>"
      "<Value value=\"a\"/><Value value=\"b\"/><FieldRef field=\"o\"/></DerivedField>"
      "<DerivedField name=\"g\" optype=\"categorical\" dataType=\"boolean\"><Apply function=\"greaterThan\">"
      "<FieldRef field=\"k\"/><Constant dataType=\"string\">a</Constant></Apply></DerivedField></LocalTransformations>";
  const std::string g = "<SimplePredicate field=\"g\" operator=\"equal\" value=\"true\"/>";
  CHECK(load_error(doc(df("string", "categorical", {"b", "a"}), g, "", local)) ==
        twice("DerivedField \"k\"", 1, 3, "b", "b"));
  CHECK(loads(doc(df("string", "categorical", {"b", "a"}), eq, "", local.substr(0, local.find("<DerivedField name=\"g\"")) +
                                                               "</LocalTransformations>")));
  // Without a repeat the order is the Values' sequence, as before.
  cpmml::Model ordered = load(doc(df("string", "ordinal", {"b", "a"}), gt("b")));
  CHECK(ordered.evaluate({{"o", "a"}}).as_string() == "gt");
  CHECK(ordered.evaluate({{"o", "b"}}).as_string() == "no");
}

// Design item P6.70 (B75, decision (35b), decided 2026-11-29 after P6.69):
// an `if` whose THEN and ELSE are a boolean and a string or a number has no
// common type unless its position takes its value as a string (P6.21, B73):
// Functions.html, "boolean dataTypes can not be mixed with other types in a
// defined function without explicitly defining the expected output
// dataType". Everywhere else it is a load error, E-TYPE-BOOLEAN-MIXED, in
// the engine and the binder's report by one rule and one message
// (bind::boolean_mixed_if_refused). Each refused document loads on base
// f4eac1c, which cast the mix as a double: an untyped OutputField over
// if(b, s, bb) wrote -1.0 (the pool code of the input q), 1.0 and 0.0
// (JPMML 1.7.7: q, true, false; D120).
static void boolean_mixed_if() {
  const auto doc = [](const std::string& outputs, const std::string& td = "") {
    return std::string(R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary>
    <DataField name="b" optype="categorical" dataType="boolean"/>
    <DataField name="c" optype="categorical" dataType="boolean"/>
    <DataField name="bb" optype="categorical" dataType="boolean"/>
    <DataField name="s" optype="categorical" dataType="string"/>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="i" optype="continuous" dataType="integer"/>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>)") +
           (td.empty() ? std::string() : "<TransformationDictionary>" + td + "</TransformationDictionary>") + R"(
  <RegressionModel functionName="regression">
    <MiningSchema><MiningField name="b"/><MiningField name="c"/><MiningField name="bb"/><MiningField name="s"/>
      <MiningField name="x"/><MiningField name="i"/><MiningField name="y" usageType="target"/></MiningSchema>
    <Output>)" + outputs + R"(</Output>
    <RegressionTable intercept="0"><NumericPredictor name="x" coefficient="1"/></RegressionTable>
  </RegressionModel>
</PMML>)";
  };
  const auto of = [](const std::string& expression, const std::string& type = "") {
    return R"(<OutputField name="o" feature="transformedValue")" +
           (type.empty() ? std::string() : " dataType=\"" + type + "\"") + ">" + expression + "</OutputField>";
  };
  const auto df = [](const std::string& expression, const std::string& type) {
    return R"(<DerivedField name="d" optype="categorical" dataType=")" + type + R"(">)" + expression +
           "</DerivedField>";
  };
  const auto call = [](const std::string& function, const std::string& arguments) {
    return R"(<Apply function=")" + function + R"(">)" + arguments + "</Apply>";
  };
  const std::string b = R"(<FieldRef field="b"/>)", c = R"(<FieldRef field="c"/>)", bb = R"(<FieldRef field="bb"/>)",
                    s = R"(<FieldRef field="s"/>)", x = R"(<FieldRef field="x"/>)", i = R"(<FieldRef field="i"/>)";
  const std::string sb = call("if", b + s + bb), xb = call("if", b + x + bb), bi = call("if", b + bb + i);
  // The engine's load error and the binder's diagnostics, which must carry
  // the engine's message after the location.
  const auto refused = [](const std::string& document, const std::string& where, const std::string& then_else) {
    const std::string error = load_error(document);
    const std::string head = "E-TYPE-BOOLEAN-MIXED: Apply \"if\" in " + where + ": " + then_else +
                             ": no common type (Functions.html: boolean \"can not be mixed with other types\" "
                             "\"without explicitly defining the expected output dataType\", and no string position "
                             "defines it here; Q7; D7, P6.21, P6.70)";
    if (error != head) {
      std::cerr << "  engine: " << error << "\n  wanted: " << head << "\n";
      return false;
    }
    const std::string detail = head.substr(head.find(then_else));
    const cpmml::bind::Binder binder(document);
    std::size_t mixed = 0;
    for (const auto& d : binder.diagnostics().all()) {
      if (d.code != "E-TYPE-BOOLEAN-MIXED") continue;
      mixed++;
      if (d.message.size() < detail.size() ||
          d.message.compare(d.message.size() - detail.size(), detail.size(), detail) != 0) {
        std::cerr << "  binder: " << d.message << "\n";
        return false;
      }
    }
    if (mixed != 1) std::cerr << "  binder: " << mixed << " E-TYPE-BOOLEAN-MIXED\n";
    return mixed == 1;
  };
  const auto clean = [](const std::string& document) {
    if (!load_error(document).empty()) return false;
    const cpmml::bind::Binder binder(document);
    for (const auto& d : binder.diagnostics().all())
      if (d.code == "E-TYPE-BOOLEAN-MIXED") return false;
    return true;
  };

  // An OutputField without dataType (B75): base wrote -1.0, 1.0, 0.0.
  CHECK(refused(doc(of(sb)), "RegressionModel", "THEN is string and ELSE is boolean"));
  CHECK(refused(doc(of(xb)), "RegressionModel", "THEN is double and ELSE is boolean"));
  CHECK(refused(doc(of(bi)), "RegressionModel", "THEN is boolean and ELSE is integer"));
  CHECK(refused(doc(of(call("if", b + R"(<Constant dataType="boolean">true</Constant><Constant>z</Constant>)"))),
                "RegressionModel", "THEN is boolean and ELSE is string"));
  // A number or boolean OutputField or DerivedField.
  CHECK(refused(doc(of(xb, "double")), "RegressionModel", "THEN is double and ELSE is boolean"));
  CHECK(refused(doc(of(bi, "integer")), "RegressionModel", "THEN is boolean and ELSE is integer"));
  CHECK(refused(doc(of(sb, "boolean")), "RegressionModel", "THEN is string and ELSE is boolean"));
  CHECK(refused(doc(of(R"(<FieldRef field="d"/>)", "double"), df(xb, "double")), "the TransformationDictionary",
                "THEN is double and ELSE is boolean"));
  CHECK(refused(doc(of(R"(<FieldRef field="d"/>)", "boolean"), df(sb, "boolean")), "the TransformationDictionary",
                "THEN is string and ELSE is boolean"));
  // An unreferenced TransformationDictionary field too.
  CHECK(refused(doc(of(s, "string"), df(sb, "double")), "the TransformationDictionary",
                "THEN is string and ELSE is boolean"));
  // An argument of a function whose parameter is not a string.
  CHECK(refused(doc(of(call("+", xb + x), "double")), "RegressionModel", "THEN is double and ELSE is boolean"));
  CHECK(refused(doc(of(call("equal", sb + s), "boolean")), "RegressionModel", "THEN is string and ELSE is boolean"));
  CHECK(refused(doc(of(call("not", sb), "boolean")), "RegressionModel", "THEN is string and ELSE is boolean"));
  CHECK(refused(doc(of(call("if", sb + s + s), "string")), "RegressionModel", "THEN is string and ELSE is boolean"));
  // The branch of an outer if that is not taken as a string.
  CHECK(refused(doc(of(call("if", c + xb + x), "double")), "RegressionModel", "THEN is double and ELSE is boolean"));
  CHECK(refused(doc(of(call("if", c + sb + s))), "RegressionModel", "THEN is string and ELSE is boolean"));

  // Controls: a string position defines the output dataType (P6.21), and an
  // if without a boolean branch, or of two booleans, is no mix.
  CHECK(clean(doc(of(sb, "string"))));
  CHECK(clean(doc(of(call("if", c + sb + s), "string"))));
  CHECK(clean(doc(of(call("concat", xb + s), "string"))));
  CHECK(clean(doc(of(call("stringLength", sb), "integer"))));
  CHECK(clean(doc(of(R"(<FieldRef field="d"/>)", "string"), df(sb, "string"))));
  CHECK(clean(doc(of(call("if", b + s + x)))));
  CHECK(clean(doc(of(call("if", b + bb + c)))));
  CHECK(clean(doc(of(call("if", b + bb)))));
  {
    const cpmml::Model m = load(doc(of(sb, "string")));
    CHECK(m.evaluate({{"b", "false"}, {"c", "true"}, {"bb", "true"}, {"s", "q"}, {"x", "1"}, {"i", "1"}})
              .str_outputs()["o"] == "true");
  }
}

// Design item P6.72 (B116, decision (35d), decided 2026-11-29 after P6.69):
// a MiningModel whose functionName is classification and whose
// multipleModelMethod is median is a load error, E-CLASSIFICATION-MEDIAN, in
// the engine (MultipleModelMethod's constructor) and the binder's report by
// one rule and one message (bind::classification_median_refused).
// MultipleModels.html applies median "to the predicted probabilities of
// target categories in each of the models used for the case"; base 2482c47
// read the segments' predicted classes as numbers instead: an integer target
// predicted the median class with no probability (classes 1, 2, 1 at x = 7
// gave 1 where JPMML 1.7.7's median of probabilities gives 2), a string
// target failed every record ('"a" is not a number'). Probes
// p6zg/p6_72_classification_median/probe (and p6o's med_*). JPMML 1.7.7
// implements the median of probabilities (D121).
static void classification_median() {
  const auto tree = [](const char* low, const char* high) {
    return std::string(R"(<Segment><True/><TreeModel functionName="classification"><MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema><Node score=")") +
           low + R"("><True/><Node score=")" + low + R"("><SimplePredicate field="x" operator="lessThan" value="5"/><ScoreDistribution value=")" +
           low + R"(" recordCount="7" probability="0.7"/><ScoreDistribution value=")" + high +
           R"(" recordCount="3" probability="0.3"/></Node><Node score=")" + high + R"("><True/><ScoreDistribution value=")" +
           low + R"(" recordCount="2" probability="0.2"/><ScoreDistribution value=")" + high +
           R"(" recordCount="8" probability="0.8"/></Node></Node></TreeModel></Segment>)";
  };
  const auto doc = [](const std::string& type, const std::string& values, const std::string& model_attributes,
                      const std::string& method, const std::string& segments, const char* function = "classification") {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
<DataDictionary><DataField name="x" optype="continuous" dataType="double"/><DataField name="y" optype="categorical" dataType=")" +
           type + "\">" + values + R"(</DataField></DataDictionary>
<MiningModel functionName=")" + function + "\"" + model_attributes +
           R"(><MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>
<Segmentation multipleModelMethod=")" +
           method + "\">" + segments + "</Segmentation></MiningModel></PMML>";
  };
  const std::string strings = R"(<Value value="a"/><Value value="b"/>)";
  const std::string integers = R"(<Value value="1"/><Value value="2"/>)";
  const std::string s3 = tree("a", "b") + tree("b", "a") + tree("a", "b");
  const std::string i3 = tree("1", "2") + tree("2", "1") + tree("1", "2");
  const std::string message =
      "multipleModelMethod=\"median\" under functionName=\"classification\" is not implemented: cPMML has no median "
      "of the segments' predicted probabilities, and a median of their predicted classes is not the spec's method "
      "(MultipleModels.html: \"average, weightedAverage, median, weightedMedian, and max are applied to the "
      "predicted probabilities of target categories in each of the models used for the case, then the winning "
      "category is selected based on the highest combined probability\"; P6.72, B116)";
  // A string target (base: every record failed) and an integer target
  // (base: the median class, no probability).
  CHECK(load_error(doc("string", strings, R"( modelName="med")", "median", s3)) ==
        "E-CLASSIFICATION-MEDIAN: MiningModel \"med\": " + message);
  CHECK(load_error(doc("integer", integers, "", "median", i3)) == "E-CLASSIFICATION-MEDIAN: MiningModel: " + message);
  // A nested classification MiningModel with median, inside a selectFirst one.
  const std::string nested =
      R"(<Segment><True/><MiningModel functionName="classification" modelName="inner"><MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema><Segmentation multipleModelMethod="median">)" +
      s3 + "</Segmentation></MiningModel></Segment>";
  CHECK(load_error(doc("string", strings, "", "selectFirst", nested)) ==
        "E-CLASSIFICATION-MEDIAN: MiningModel \"inner\": " + message);
  // Unchanged: the other classification methods over the same segments, and
  // weightedMedian's own refusal.
  CHECK(at_x(doc("string", strings, "", "average", s3), "7") == "b");
  CHECK(at_x(doc("string", strings, "", "max", s3), "1") == "a");
  CHECK(at_x(doc("string", strings, "", "majorityVote", s3), "1") == "a");
  CHECK(load_error(doc("string", strings, "", "weightedMedian", s3)) ==
        "weightedMedian not supported for this mining function");
  // Regression keeps its median of predicted values (2 of 1, 2, 4).
  const auto reg = [](const char* intercept) {
    return std::string(R"(<Segment><True/><RegressionModel functionName="regression"><MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema><RegressionTable intercept=")") +
           intercept + R"("/></RegressionModel></Segment>)";
  };
  const std::string regression = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
<DataDictionary><DataField name="x" optype="continuous" dataType="double"/><DataField name="y" optype="continuous" dataType="double"/></DataDictionary>
<MiningModel functionName="regression"><MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>
<Segmentation multipleModelMethod="median">)" + reg("1") + reg("4") + reg("2") +
                                 "</Segmentation></MiningModel></PMML>";
  CHECK(at_x(regression, "0") == "2.0");
}

int main() {
  segment_scope_fields();
  bound_predicates();
  boolean_mixed();
  xsd_double();
  xsd_integer();
  xsd_boolean();
  locale_independent();
  typed_getters();
  malformed_documents();
  absent_attributes();
  invalid_inputs();
  names_and_scopes();
  document_text();
  constants();
  no_silent_fallbacks();
  ordering();
  arity();
  if_condition();
  boolean_arguments();
  surrogate_errors();
  writer_round_trip();
  trailing_blanks();
  document_category_blanks();
  ordinal_value_unknown();
  ordinal_numeric_order();
  categorical_ordering();
  dag_dropped_input_order();
  derived_referenced_only();
  derived_referenced_forest();
  segment_active_parent_local();
  derived_referenced_names();
  predictorterm_name_not_reference();
  document_empty_cells();
  prepare_results();
  nan_value_lists();
  datafield_value_not_of_type();
  text_content();
  naivebayes_distributions();
  naivebayes_stat_classes();
  naivebayes_duplicate_counts();
  naivebayes_negative_zero_classes();
  grm_negative_zero_pcells();
  target_category_blanks();
  knn_direct_training_cells();
  knn_derived_training_cells();
  one_entry_per_class();
  duplicate_category_merges();
  target_of_prediction();
  regression_normalizations();
  classification_residual_no_distribution();
  neural_network_targets();
  duplicate_entries();
  approved_load_errors();
  blank_text_twice();
  nan_key_messages();
  datafield_value_properties();
  ordinal_value_places();
  neural_network_layers();
  neural_regression_unused_rbf_cons();
  neural_alias_norm_linear_cons();
  neural_invert_descending();
  boolean_mixed_if();
  classification_median();

  if (failures) std::cerr << failures << " check(s) failed\n";
  return failures;
}
