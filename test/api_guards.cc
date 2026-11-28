
/*******************************************************************************
 * Guards that the fixture suite cannot express.
 *
 * Every other test here loads a model and compares scores, which only exercises
 * paths a well-formed document reaches. These are the opposite: default-
 * constructed API objects, empty containers, and a document that is malformed in
 * a way the parser used to accept and then crash on.
 *
 * Each assertion below fails by segfault, hang or stack overflow on the code it
 * was written against, not by returning a wrong value.
 *******************************************************************************/

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <set>
#include <string>
#include <vector>

#include "cPMML.h"
#include "core/internal_score.h"
#include "utils/csvreader.h"
#include "utils/utils.h"

static int failures = 0;

#define CHECK(cond)                                                                  \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << "  " << #cond << "\n";  \
      ++failures;                                                                    \
    }                                                                                \
  } while (0)

// A default-constructed Result holds no score. Every accessor has to answer for
// that, not just empty(): declaring a Result before a branch assigns it is the
// first thing a caller writes.
static void default_result_is_answerable() {
  cpmml::Result result;

  CHECK(result.empty());
  CHECK(result.as_string().empty());
  CHECK(is_double_min(result.as_double()));
  CHECK(result.distribution().empty());
  CHECK(result.num_outputs().empty());
  CHECK(result.str_outputs().empty());
  CHECK(result.series().empty());
  CHECK(result.series_with_variance().empty());
}

// A default-constructed Model has nothing to score with, and unlike Result there
// is no sensible empty answer -- so it must throw rather than dereference null.
static void default_model_throws() {
  cpmml::Model model;

  const auto throws = [](auto&& call) {
    try {
      call();
    } catch (const cpmml::InvalidValueException&) {
      return true;
    } catch (...) {
      return false;
    }
    return false;
  };

  CHECK(throws([&] { return model.evaluate(cpmml::Input{}); }));
  CHECK(throws([&] { return model.validate(cpmml::Input{}); }));
  CHECK(throws([&] { return model.output_name(); }));
  CHECK(throws([&] { return model.mining_function(); }));
  CHECK(throws([&] { return model.target_names(); }));
}

// mkstring opened by advancing a lookahead iterator past cbegin(), which has
// nowhere to go when the container is empty.
static void mkstring_handles_empty() {
  CHECK(mkstring(std::vector<int>{}) == "[]");
  CHECK(mkstring(std::set<std::string>{}) == "[]");
  CHECK(mkstring(std::vector<std::pair<std::string, std::string>>{}) == "[]");

  // Non-empty output must not have changed shape while fixing that.
  CHECK(mkstring(std::vector<int>{1}) == "[1]");
  CHECK(mkstring(std::vector<int>{1, 2, 3}) == "[1,2,3]");
  CHECK(mkstring(std::vector<int>{1, 2}, ";") == "[1;2]");
}

// A DerivedField that reaches itself through its own inputs. DagBuilder marked a
// field visited only after resolving it, so this recursed until the stack ran
// out -- at load time, on a document the parser otherwise accepts.
static const char* CYCLIC_PMML = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4">
  <DataDictionary numberOfFields="1">
    <DataField name="x" optype="continuous" dataType="double"/>
  </DataDictionary>
  <TransformationDictionary>
    <DerivedField name="a" optype="continuous" dataType="double">
      <Apply function="+"><FieldRef field="b"/><Constant>1</Constant></Apply>
    </DerivedField>
    <DerivedField name="b" optype="continuous" dataType="double">
      <Apply function="+"><FieldRef field="a"/><Constant>1</Constant></Apply>
    </DerivedField>
  </TransformationDictionary>
  <RegressionModel functionName="regression">
    <MiningSchema>
      <MiningField name="x" usageType="active"/>
      <MiningField name="a" usageType="active"/>
    </MiningSchema>
    <RegressionTable intercept="0.0">
      <NumericPredictor name="x" coefficient="1.0"/>
    </RegressionTable>
  </RegressionModel>
</PMML>
)";

static void cyclic_derived_fields_are_rejected() {
  const std::string path = "cyclic_derivedfield.pmml";
  {
    FILE* out = std::fopen(path.c_str(), "w");
    if (out == nullptr) {
      std::cerr << "FAIL could not write " << path << "\n";
      ++failures;
      return;
    }
    std::fputs(CYCLIC_PMML, out);
    std::fclose(out);
  }

  bool rejected = false;
  try {
    cpmml::Model model(path, false);
  } catch (const cpmml::Exception&) {
    rejected = true;  // any library exception beats recursing off the stack
  }
  CHECK(rejected);

  std::remove(path.c_str());
}

// A BaselineModel test statistic that cPMML cannot compute must be refused at
// load. Every one of these needs an observed distribution aggregated over a
// window of records; cPMML scores one record at a time, and what it used to do
// with "chiSquare" -- difference a category's encoded value against that
// category's count -- is not a quantity at all. Anything it failed to recognise,
// CUSUM and scalarProduct included, silently became a logProb the spec does not
// define.
static const char* BASELINE_PMML_TEMPLATE = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4">
  <DataDictionary numberOfFields="2">
    <DataField name="v" optype="continuous" dataType="double"/>
    <DataField name="s" optype="continuous" dataType="double"/>
  </DataDictionary>
  <BaselineModel functionName="regression">
    <MiningSchema>
      <MiningField name="v" usageType="active"/>
      <MiningField name="s" usageType="predicted"/>
    </MiningSchema>
    <TestDistributions field="v" testStatistic="@STAT@">
      <Baseline>@BASELINE@</Baseline>
    </TestDistributions>
  </BaselineModel>
</PMML>
)";

static bool baseline_loads(const std::string& statistic, const std::string& baseline) {
  std::string pmml = BASELINE_PMML_TEMPLATE;
  pmml.replace(pmml.find("@STAT@"), 6, statistic);
  pmml.replace(pmml.find("@BASELINE@"), 10, baseline);

  const std::string path = "baseline_guard.pmml";
  FILE* out = std::fopen(path.c_str(), "w");
  if (out == nullptr) {
    std::cerr << "FAIL could not write " << path << "\n";
    ++failures;
    return false;
  }
  std::fputs(pmml.c_str(), out);
  std::fclose(out);

  bool loaded = false;
  try {
    cpmml::Model model(path, false);
    loaded = true;
  } catch (const cpmml::Exception&) {
  }

  std::remove(path.c_str());
  return loaded;
}

static void unsupported_baseline_statistics_are_rejected() {
  const std::string gaussian = R"(<GaussianDistribution mean="35.0" variance="100.0"/>)";
  const std::string counts =
      R"(<CountTable><FieldValue field="v" value="1" count="10"/></CountTable>)";

  CHECK(baseline_loads("zValue", gaussian));
  CHECK(!baseline_loads("zScore", gaussian));  // not a PMML token: the spec spells it zValue

  CHECK(!baseline_loads("chiSquareIndependence", counts));
  CHECK(!baseline_loads("chiSquareDistribution", counts));
  CHECK(!baseline_loads("chiSquare", counts));
  CHECK(!baseline_loads("CUSUM", gaussian));
  CHECK(!baseline_loads("scalarProduct", counts));
  CHECK(!baseline_loads("notAStatistic", gaussian));

  // zValue needs a mean and a variance, which a count table does not supply,
  // and sqrt(0) would make the division that follows 1/0.
  CHECK(!baseline_loads("zValue", counts));
  CHECK(!baseline_loads("zValue", R"(<GaussianDistribution mean="1.0" variance="0.0"/>)"));
}

// getline into a fixed 8192-byte buffer sets failbit on a longer line, so one
// over-long row did not merely truncate itself: it wedged the stream and every
// row after it read as end-of-file, ending a fixture early and silently.
static void csvreader_reads_past_a_long_row() {
  const std::string path = "long_row.csv";
  {
    FILE* out = std::fopen(path.c_str(), "w");
    if (out == nullptr) {
      std::cerr << "FAIL could not write " << path << "\n";
      ++failures;
      return;
    }
    std::fputs("a,b\n", out);
    std::fputs((std::string(20000, 'x') + ",1\n").c_str(), out);
    std::fputs("short,2\n", out);
    std::fputs("\"say \"\"hi\"\"\",3\n", out);  // "" is one literal quote
    std::fclose(out);
  }

  CSVReader reader(path);
  const auto first = reader.read();
  const auto second = reader.read();
  const auto third = reader.read();

  CHECK(first.count("a") && first.at("a").size() == 20000);
  CHECK(first.count("b") && first.at("b") == "1");
  CHECK(second.count("a") && second.at("a") == "short");  // empty before the fix
  CHECK(third.count("a") && third.at("a") == "say \"hi\"");
  CHECK(third.count("b") && third.at("b") == "3");

  std::remove(path.c_str());
}

// MeanClusterDistances is "required when the algorithm type is clusterMeanDist"
// and its array length must match the cluster count -- an off-by-one there
// silently divides by the wrong cluster's mean, which is the same class of
// error as not dividing at all.
static const char* ANOMALY_PMML_TEMPLATE = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4">
  <DataDictionary numberOfFields="2">
    <DataField name="a" optype="continuous" dataType="double"/>
    <DataField name="s" optype="continuous" dataType="double"/>
  </DataDictionary>
  <AnomalyDetectionModel functionName="regression" algorithmType="@ALGO@">
    <MiningSchema>
      <MiningField name="a" usageType="active"/>
    </MiningSchema>
    <ClusteringModel functionName="clustering" modelClass="centerBased" numberOfClusters="2">
      <MiningSchema>
        <MiningField name="a" usageType="active"/>
        <MiningField name="s" usageType="predicted"/>
      </MiningSchema>
      <ComparisonMeasure kind="distance"><euclidean/></ComparisonMeasure>
      <ClusteringField field="a"/>
      <Cluster name="1"><Array n="1" type="real">0.0</Array></Cluster>
      <Cluster name="2"><Array n="1" type="real">1.0</Array></Cluster>
    </ClusteringModel>@MCD@
  </AnomalyDetectionModel>
</PMML>
)";

static bool anomaly_loads(const std::string& algo, const std::string& mcd) {
  std::string pmml = ANOMALY_PMML_TEMPLATE;
  pmml.replace(pmml.find("@ALGO@"), 6, algo);
  pmml.replace(pmml.find("@MCD@"), 5, mcd);

  const std::string path = "anomaly_guard.pmml";
  FILE* out = std::fopen(path.c_str(), "w");
  if (out == nullptr) {
    std::cerr << "FAIL could not write " << path << "\n";
    ++failures;
    return false;
  }
  std::fputs(pmml.c_str(), out);
  std::fclose(out);

  bool loaded = false;
  try {
    cpmml::Model model(path, false);
    loaded = true;
  } catch (const cpmml::Exception&) {
  }

  std::remove(path.c_str());
  return loaded;
}

static void mean_cluster_distances_is_validated() {
  const std::string two = R"(
    <MeanClusterDistances><Array n="2" type="real">0.5 0.25</Array></MeanClusterDistances>)";
  const std::string three = R"(
    <MeanClusterDistances><Array n="3" type="real">0.5 0.25 0.1</Array></MeanClusterDistances>)";
  const std::string negative = R"(
    <MeanClusterDistances><Array n="2" type="real">0.5 -0.25</Array></MeanClusterDistances>)";

  CHECK(anomaly_loads("clusterMeanDist", two));

  CHECK(!anomaly_loads("clusterMeanDist", ""));        // required for this algorithm
  CHECK(!anomaly_loads("clusterMeanDist", three));     // one entry per cluster
  CHECK(!anomaly_loads("clusterMeanDist", negative));  // "an array of non-negative real values"

  // Not "iforest" used to mean "score the inner model raw", so clusterMeanDist,
  // an unknown value and an absent attribute were one branch.
  CHECK(!anomaly_loads("other", ""));
  CHECK(!anomaly_loads("notAnAlgorithm", ""));
  CHECK(!anomaly_loads("ocsvm", two));  // MeanClusterDistances belongs to clusterMeanDist alone
}

// Every PMML enumeration used to answer an unrecognised token by guessing:
// normalizationMethod became "none", usageType became "active",
// invalidValueTreatment became "returnInvalid". Guessing here is not a degraded
// answer but a different model -- an unnormalized score read as a probability
// -- and it is invisible, because the document loads and scores. An absent
// attribute still takes its documented default; only a value that is present
// and unrecognised is a fault.
static const char* ENUM_PMML_TEMPLATE = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4">
  <DataDictionary numberOfFields="2">
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" optype="categorical" dataType="string">
      <Value value="a"/>
      <Value value="b"/>
    </DataField>
  </DataDictionary>
  <RegressionModel functionName="classification" @NORM@>
    <MiningSchema>
      <MiningField name="x" @USAGE@ @INVALID@/>
      <MiningField name="y" usageType="target"/>
    </MiningSchema>
    <RegressionTable intercept="0.0" targetCategory="a">
      <NumericPredictor name="x" coefficient="1.0"/>
    </RegressionTable>
    <RegressionTable intercept="0.0" targetCategory="b"/>
  </RegressionModel>
</PMML>
)";

static bool regression_loads(const std::string& norm, const std::string& usage, const std::string& invalid) {
  std::string pmml = ENUM_PMML_TEMPLATE;
  pmml.replace(pmml.find("@NORM@"), 6, norm);
  pmml.replace(pmml.find("@USAGE@"), 7, usage);
  pmml.replace(pmml.find("@INVALID@"), 9, invalid);

  const std::string path = "enum_guard.pmml";
  FILE* out = std::fopen(path.c_str(), "w");
  if (out == nullptr) {
    std::cerr << "FAIL could not write " << path << "\n";
    ++failures;
    return false;
  }
  std::fputs(pmml.c_str(), out);
  std::fclose(out);

  bool loaded = false;
  try {
    cpmml::Model model(path, false);
    loaded = true;
  } catch (const cpmml::Exception&) {
  }

  std::remove(path.c_str());
  return loaded;
}

static void unrecognised_enum_tokens_are_rejected() {
  const std::string active = R"(usageType="active")";

  // Absent takes the PMML default.
  CHECK(regression_loads("", "", ""));
  CHECK(regression_loads(R"(normalizationMethod="softmax")", active, R"(invalidValueTreatment="asMissing")"));

  // Present and unrecognised is a fault, not a default.
  CHECK(!regression_loads(R"(normalizationMethod="softmaxx")", active, ""));
  CHECK(!regression_loads("", R"(usageType="activ")", ""));
  CHECK(!regression_loads("", active, R"(invalidValueTreatment="asMissed")"));

  // The spec spells these two without an underscore; only the underscored form
  // used to be in the table, so a conforming document reached the fallback.
  CHECK(regression_loads("", R"(usageType="frequencyWeight")", ""));
  CHECK(regression_loads("", R"(usageType="analysisWeight")", ""));
  CHECK(regression_loads("", R"(usageType="predicted")", ""));  // pre-4.1 spelling for target
}

// A failure while scoring a record is not a failure to read the document, and a
// caller processing a batch needs to tell them apart: a ParsingException means
// every subsequent record will fail the same way, an EvaluationException is
// about this call. Both used to be ParsingException.
static const char* NONSCORABLE_PMML = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4">
  <DataDictionary numberOfFields="2">
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <RegressionModel functionName="regression" isScorable="false">
    <MiningSchema>
      <MiningField name="x" usageType="active"/>
      <MiningField name="y" usageType="target"/>
    </MiningSchema>
    <RegressionTable intercept="0.0">
      <NumericPredictor name="x" coefficient="1.0"/>
    </RegressionTable>
  </RegressionModel>
</PMML>
)";

static void scoring_failures_are_evaluation_errors() {
  const std::string path = "nonscorable.pmml";
  {
    FILE* out = std::fopen(path.c_str(), "w");
    if (out == nullptr) {
      std::cerr << "FAIL could not write " << path << "\n";
      ++failures;
      return;
    }
    std::fputs(NONSCORABLE_PMML, out);
    std::fclose(out);
  }

  bool loaded = false;
  bool evaluation_error = false;
  try {
    cpmml::Model model(path, false);
    loaded = true;  // isScorable="false" is a well-formed document
    model.evaluate(cpmml::Input{{"x", "1.0"}});
  } catch (const cpmml::EvaluationException&) {
    evaluation_error = true;
  } catch (const cpmml::Exception&) {
  }

  CHECK(loaded);
  CHECK(evaluation_error);

  std::remove(path.c_str());
}

// An outer AnomalyDetectionModel MiningField with no invalidValueTreatment
// is returnInvalid: an invalid value is refused there, even though the inner
// MiningField would have treated it asMissing. JPMML 1.7.7 (the model nested
// in a MiningModel Segment, since it cannot load AnomalyDetectionModel) throws
// ValueCheckException 'Field "x" cannot accept invalid value 20.0' at the
// outer MiningField for x=20 and x=-20, and scores x=1,z=1,w=1 as 2.0. Text
// that is not a double is invalid too, not missing: x="abc" is refused at the
// outer field ('Field "x" cannot accept invalid value "abc"'), though the inner
// field would have replaced it.
static const char* ANOMALY_OUTER_INVALID_PMML = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML version="4.4" xmlns="http://www.dmg.org/PMML-4_4">
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double"><Interval closure="closedClosed" leftMargin="-10" rightMargin="10"/></DataField>
    <DataField name="z" optype="continuous" dataType="double"/>
    <DataField name="w" optype="continuous" dataType="double"/>
    <DataField name="anomalyScore" optype="continuous" dataType="double"/>
  </DataDictionary>
  <AnomalyDetectionModel functionName="regression" algorithmType="clusterMeanDist">
    <MiningSchema>
      <MiningField name="x"/><MiningField name="z"/><MiningField name="w"/>
      <MiningField name="anomalyScore" usageType="predicted"/>
    </MiningSchema>
    <ClusteringModel functionName="clustering" modelClass="centerBased" numberOfClusters="2">
      <MiningSchema>
        <MiningField name="x" invalidValueTreatment="asMissing" missingValueReplacement="3"/><MiningField name="z"/><MiningField name="w"/>
      </MiningSchema>
      <ComparisonMeasure kind="distance"><cityBlock/></ComparisonMeasure>
      <ClusteringField field="x"/><ClusteringField field="z" fieldWeight="2"/><ClusteringField field="w"/>
      <MissingValueWeights><Array n="3" type="real">2 0 1</Array></MissingValueWeights>
      <Cluster id="1"><Array n="3" type="real">0 0 0</Array></Cluster>
      <Cluster id="2"><Array n="3" type="real">5 5 5</Array></Cluster>
    </ClusteringModel>
    <MeanClusterDistances><Array n="2" type="real">2 4</Array></MeanClusterDistances>
  </AnomalyDetectionModel>
</PMML>
)";

static void anomaly_outer_mining_field_defaults_to_return_invalid() {
  const std::string path = "anomaly_outer_invalid.pmml";
  {
    FILE* out = std::fopen(path.c_str(), "w");
    if (out == nullptr) {
      std::cerr << "FAIL could not write " << path << "\n";
      ++failures;
      return;
    }
    std::fputs(ANOMALY_OUTER_INVALID_PMML, out);
    std::fclose(out);
  }

  const auto throws = [](auto&& call) {
    try {
      call();
    } catch (const cpmml::InvalidValueException&) {
      return true;
    } catch (...) {
      return false;
    }
    return false;
  };

  try {
    cpmml::Model model(path, false);
    const cpmml::Input valid{{"x", "1"}, {"z", "1"}, {"w", "1"}};
    const cpmml::Input high{{"x", "20"}, {"z", "1"}, {"w", "1"}};
    const cpmml::Input low{{"x", "-20"}, {"z", "2"}, {"w", "2"}};
    const cpmml::Input text{{"x", "abc"}, {"z", "1"}, {"w", "1"}};
    CHECK(model.evaluate(valid).as_double() == 2.0);
    CHECK(model.validate(valid));
    CHECK(throws([&] { return model.evaluate(high); }));
    CHECK(throws([&] { return model.evaluate(low); }));
    CHECK(!model.validate(high));
    CHECK(!model.validate(low));
    CHECK(throws([&] { return model.evaluate(text); }));
    CHECK(!model.validate(text));
  } catch (const cpmml::Exception& e) {
    std::cerr << "FAIL " << path << ": " << e.what() << "\n";
    ++failures;
  }

  std::remove(path.c_str());
}

// A transactional AssociationModel (P6.19, B71): the basket path applies the
// MiningSchema as InternalModel::score does. isScorable="false" refuses the
// record (EvaluationException); an absent item field is missing and takes
// the item MiningField's missingValueReplacement ("Coke", so the rule
// Coke -> Cracker fires); a value of another MiningField outside its Values
// fails the record under the default returnInvalid. A basket is a
// vector<string>, so the evaluator takes the basket path only when some
// input is one: the absent-item case passes the basket under another name.
static const char* ASSOCIATION_BASKET_PMML_TEMPLATE = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML version="4.4" xmlns="http://www.dmg.org/PMML-4_4">
  <DataDictionary numberOfFields="3">
    <DataField name="transaction" optype="categorical" dataType="string"/>
    <DataField name="item" optype="categorical" dataType="string"/>
    <DataField name="store" optype="categorical" dataType="string"><Value value="A"/><Value value="B"/></DataField>
  </DataDictionary>
  <AssociationModel functionName="associationRules" numberOfTransactions="4" numberOfItems="3" minimumSupport="0.1" minimumConfidence="0.1" numberOfItemsets="3" numberOfRules="2"%SCORABLE%>
    <MiningSchema>
      <MiningField name="transaction" usageType="group"/>
      <MiningField name="item" usageType="active" missingValueReplacement="Coke"/>
      <MiningField name="store" usageType="supplementary"/>
    </MiningSchema>
    <Output>
      <OutputField name="recommendation" feature="consequent" algorithm="recommendation" rank="1" dataType="string" optype="categorical"/>
    </Output>
    <Item id="1" value="Cracker"/>
    <Item id="2" value="Coke"/>
    <Item id="3" value="Water"/>
    <Itemset id="1"><ItemRef itemRef="1"/></Itemset>
    <Itemset id="2"><ItemRef itemRef="2"/></Itemset>
    <Itemset id="3"><ItemRef itemRef="3"/></Itemset>
    <AssociationRule id="r1" support="0.5" confidence="0.9" antecedent="1" consequent="3"/>
    <AssociationRule id="r2" support="0.5" confidence="0.8" antecedent="2" consequent="1"/>
  </AssociationModel>
</PMML>
)";

static void association_basket_applies_the_mining_schema() {
  const std::string path = "association_basket.pmml";
  const auto write = [&](const std::string& scorable) {
    std::string doc = ASSOCIATION_BASKET_PMML_TEMPLATE;
    doc.replace(doc.find("%SCORABLE%"), 10, scorable);
    FILE* out = std::fopen(path.c_str(), "w");
    if (out == nullptr) return false;
    std::fputs(doc.c_str(), out);
    std::fclose(out);
    return true;
  };
  const auto basket = [](std::vector<std::string> items) { return cpmml::FieldValue(std::move(items)); };

  if (!write("")) {
    std::cerr << "FAIL could not write " << path << "\n";
    ++failures;
    return;
  }
  try {
    cpmml::Model model(path, false);
    CHECK(model.evaluate(cpmml::Input{{"item", basket({"Cracker"})}}).as_string() == "Water");
    CHECK(model.evaluate(cpmml::Input{{"item", basket({"Cracker"})}, {"store", "A"}}).as_string() == "Water");
    // The absent item field takes its replacement, Coke.
    CHECK(model.evaluate(cpmml::Input{{"other", basket({"Cracker"})}}).as_string() == "Cracker");
    bool invalid = false;
    try {
      model.evaluate(cpmml::Input{{"item", basket({"Cracker"})}, {"store", "C"}});
    } catch (const cpmml::InvalidValueException&) {
      invalid = true;
    }
    CHECK(invalid);
  } catch (const cpmml::Exception& e) {
    std::cerr << "FAIL " << path << ": " << e.what() << "\n";
    ++failures;
  }

  if (!write(" isScorable=\"false\"")) {
    std::cerr << "FAIL could not write " << path << "\n";
    ++failures;
    return;
  }
  bool evaluation_error = false;
  try {
    cpmml::Model model(path, false);
    model.evaluate(cpmml::Input{{"item", basket({"Cracker"})}});
  } catch (const cpmml::EvaluationException&) {
    evaluation_error = true;
  } catch (const cpmml::Exception&) {
  }
  CHECK(evaluation_error);

  std::remove(path.c_str());
}

// Model::from_buffer and Model::from_stream (design P6.47, decision (19a)):
// the bytes are a zip archive (its first entry the document) or the XML text,
// and once read they are loaded as the path constructors load a file, so a
// document scores and fails alike whatever the source, with the same
// messages. The caller's bytes are not used after the call returns.
static const char* const MEMORY_PMML = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4">
  <Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" optype="continuous" dataType="double"/>
  </DataDictionary>
  <RegressionModel functionName="regression">
    <MiningSchema>
      <MiningField name="x"/>
      <MiningField name="y" usageType="target"/>
    </MiningSchema>
    <RegressionTable intercept="1">
      <NumericPredictor name="x" coefficient="2"/>
    </RegressionTable>
  </RegressionModel>
</PMML>
)";

// A zip archive in memory holding `entries` (name, content) in order; a name
// ending in '/' is a directory entry.
static std::string zip_of(const std::vector<std::pair<std::string, std::string>>& entries) {
  mz_zip_archive zip;
  memset(&zip, 0, sizeof(zip));
  if (!mz_zip_writer_init_heap(&zip, 0, 0)) return {};
  for (const auto& [name, content] : entries)
    if (!mz_zip_writer_add_mem(&zip, name.c_str(), content.data(), content.size(), MZ_DEFAULT_COMPRESSION)) {
      mz_zip_writer_end(&zip);
      return {};
    }
  void* data = nullptr;
  size_t size = 0;
  if (!mz_zip_writer_finalize_heap_archive(&zip, &data, &size)) {
    mz_zip_writer_end(&zip);
    return {};
  }
  std::string bytes(static_cast<const char*>(data), size);
  mz_zip_writer_end(&zip);  // frees the heap archive
  return bytes;
}

static bool write_file(const std::string& path, const std::string& bytes) {
  FILE* out = std::fopen(path.c_str(), "wb");
  if (out == nullptr) return false;
  const bool ok = std::fwrite(bytes.data(), 1, bytes.size(), out) == bytes.size();
  return std::fclose(out) == 0 && ok;
}

// The message of the ParsingException `load` throws, or "" when it loads or
// throws anything else (which fails the check that compares it).
template <class Load>
static std::string parsing_error(Load load) {
  try {
    load();
  } catch (const cpmml::ParsingException& e) {
    return e.what();
  } catch (...) {
    return "<not a ParsingException>";
  }
  return "<loaded>";
}

static double predicted(const cpmml::Model& model, const std::string& x) {
  return model.evaluate(cpmml::Input{{"x", x}}).as_double();
}

static void loading_from_memory_and_streams() {
  const std::string xml = MEMORY_PMML;
  const std::string zip = zip_of({{"model.pmml", xml}});
  CHECK(zip.size() > 4 && zip.compare(0, 4, "PK\x03\x04") == 0);

  // The document by every source, its buffer overwritten and freed before it
  // scores.
  {
    auto bytes = std::make_unique<std::vector<char>>(xml.begin(), xml.end());
    const cpmml::Model model = cpmml::Model::from_buffer(bytes->data(), bytes->size());
    std::fill(bytes->begin(), bytes->end(), '#');
    bytes.reset();
    CHECK(predicted(model, "3") == 7.0);
    CHECK(model.mining_function() == "REGRESSION");
    CHECK(model.output_name() == "y");
  }
  {
    auto bytes = std::make_unique<std::vector<char>>(zip.begin(), zip.end());
    const cpmml::Model model = cpmml::Model::from_buffer(bytes->data(), bytes->size());
    std::fill(bytes->begin(), bytes->end(), '#');
    bytes.reset();
    CHECK(predicted(model, "3") == 7.0);
  }
  {
    auto text = std::make_unique<std::string>(xml);
    const cpmml::Model model = cpmml::Model::from_buffer(*text);  // std::string_view
    text->assign(text->size(), '#');
    text.reset();
    CHECK(predicted(model, "-1") == -1.0);
  }
  CHECK(predicted(cpmml::Model::from_buffer(std::string_view(zip)), "0") == 1.0);
  {
    // Read through the stream's buffer: its state bits are left as they
    // were, the buffer at its end, so the next read sets eofbit.
    std::istringstream in(xml);
    CHECK(predicted(cpmml::Model::from_stream(in), "1") == 3.0);
    CHECK(in.good());
    CHECK(in.get() == std::char_traits<char>::eof());
    CHECK(in.eof());
  }
  {
    // A stream whose exceptions mask names failbit, badbit and eofbit loads
    // (std::istream::read at the end would throw std::ios_base::failure),
    // and its errors are ParsingExceptions.
    std::istringstream in(xml);
    in.exceptions(std::ios::failbit | std::ios::badbit | std::ios::eofbit);
    CHECK(predicted(cpmml::Model::from_stream(in), "1") == 3.0);
    std::istringstream zip_in(zip, std::ios::in | std::ios::binary);
    zip_in.exceptions(std::ios::failbit | std::ios::badbit);
    CHECK(predicted(cpmml::Model::from_stream(zip_in), "1") == 3.0);
    std::istringstream empty("");
    empty.exceptions(std::ios::failbit | std::ios::badbit | std::ios::eofbit);
    CHECK(parsing_error([&] { cpmml::Model::from_stream(empty); }) == "cannot load a model from an empty stream");
    std::ifstream missing;
    missing.exceptions(std::ios::failbit | std::ios::badbit);
    try {
      missing.open("no_such_model.pmml", std::ios::binary);
    } catch (const std::ios_base::failure&) {
    }
    CHECK(parsing_error([&] { cpmml::Model::from_stream(missing); }) ==
          "cannot load a model from a stream in a failed state");
  }
  {
    // A stream buffer that throws while it is read.
    struct ThrowingBuffer : std::streambuf {
      int_type underflow() override { throw std::runtime_error("device lost"); }
    } buffer;
    std::istream in(&buffer);
    CHECK(parsing_error([&] { cpmml::Model::from_stream(in); }) == "the stream failed while the model was read");
    in.exceptions(std::ios::badbit);
    CHECK(parsing_error([&] { cpmml::Model::from_stream(in); }) == "the stream failed while the model was read");
  }
  {
    std::istringstream in(zip, std::ios::in | std::ios::binary);
    CHECK(predicted(cpmml::Model::from_stream(in), "1") == 3.0);
  }
  {
    // A stream read from its current position: what comes before is not read.
    std::istringstream in("garbage" + xml);
    in.seekg(7);
    CHECK(predicted(cpmml::Model::from_stream(in), "2") == 5.0);
  }
  {
    // A stream larger than the reader's first block (64 KiB).
    std::string large = xml;
    large.insert(large.find("<Header/>"), "<!--" + std::string(200000, 'c') + "-->");
    std::istringstream in(large);
    CHECK(predicted(cpmml::Model::from_stream(in), "2") == 5.0);
  }

  // Errors of the bytes themselves.
  CHECK(parsing_error([] { cpmml::Model::from_buffer(nullptr, 0); }) == "cannot load a model from an empty buffer");
  CHECK(parsing_error([] { cpmml::Model::from_buffer(std::string_view()); }) ==
        "cannot load a model from an empty buffer");
  CHECK(parsing_error([] { cpmml::Model::from_buffer(nullptr, 3); }) == "cannot load a model from a null buffer");
  {
    std::istringstream in("");
    CHECK(parsing_error([&] { cpmml::Model::from_stream(in); }) == "cannot load a model from an empty stream");
  }
  {
    std::istringstream in(xml);
    in.setstate(std::ios::failbit);
    CHECK(parsing_error([&] { cpmml::Model::from_stream(in); }) ==
          "cannot load a model from a stream in a failed state");
  }
  {
    std::ifstream in("no_such_model.pmml", std::ios::binary);
    CHECK(parsing_error([&] { cpmml::Model::from_stream(in); }) ==
          "cannot load a model from a stream in a failed state");
  }

  // The same bytes give the same error by path and from memory.
  const std::string path = "memory_source.bin";
  const auto same_error = [&](const std::string& bytes, const std::string& expected) {
    if (!write_file(path, bytes)) {
      std::cerr << "FAIL could not write " << path << "\n";
      ++failures;
      return;
    }
    const bool zipped = bytes.compare(0, 2, "PK") == 0;
    const std::string by_path = parsing_error([&] { cpmml::Model(path, zipped); });
    const std::string by_buffer = parsing_error([&] { cpmml::Model::from_buffer(bytes.data(), bytes.size()); });
    std::istringstream in(bytes, std::ios::in | std::ios::binary);
    const std::string by_stream = parsing_error([&] { cpmml::Model::from_stream(in); });
    if (by_path != expected || by_buffer != expected || by_stream != expected) {
      std::cerr << "FAIL expected \"" << expected << "\"\n  path: " << by_path << "\n  buffer: " << by_buffer
                << "\n  stream: " << by_stream << "\n";
      ++failures;
    }
  };
  same_error(zip.substr(0, zip.size() / 2), "unzip - err: reading archive");  // truncated
  same_error(zip.substr(0, 4), "unzip - err: reading archive");
  same_error(zip_of({}), "unzip - err: no file in archive");
  same_error(zip_of({{"models/", ""}, {"models/model.pmml", xml}}), "unzip - err: directory in archive");
  same_error(zip_of({{"model.pmml", "not xml"}}), "XML parsing error: No document element found");
  same_error("not xml", "XML parsing error: No document element found");
  same_error("<model/>", "not a PMML document: the root element is <model>, not <PMML>");
  same_error(zip_of({{"model.pmml", "<pmml/>"}}), "not a PMML document: the root element is <pmml>, not <PMML>");
  // P6.49: a prefixed root in a PMML namespace is the PMML element.
  same_error("<p:PMML xmlns:p=\"http://www.dmg.org/PMML-4_4\" version=\"4.4\"/>", "unsupported model type");
  same_error("<p:PMML version=\"4.4\"/>",
             "not a PMML document: the root element is <p:PMML>, whose namespace prefix \"p\" is not declared");
  same_error("<p:Model xmlns:p=\"http://www.dmg.org/PMML-4_4\"/>",
             "not a PMML document: the root element is <p:Model>, not <PMML>");
  same_error(xml.substr(0, xml.size() / 2), "XML parsing error: Error parsing start element tag");
  same_error("<PMML version=\"4.4\"/>", "unsupported model type");
  // An archive's second entry is not read: the first is the document.
  CHECK(predicted(cpmml::Model::from_buffer(zip_of({{"a.pmml", xml}, {"b.pmml", "not xml"}})), "1") == 3.0);

  // The path constructors are unchanged: Model(path, false) does not detect
  // an archive, it reads the file as XML.
  if (write_file(path, zip)) {
    CHECK(parsing_error([&] { cpmml::Model(path, false); }).rfind("XML parsing error: ", 0) == 0);
    CHECK(predicted(cpmml::Model(path, true), "1") == 3.0);
  }
  std::remove(path.c_str());
}

// Result::targets(), Result::target(name) and Model::target_names() (design
// P6.48, decision (19a)): the model's target MiningFields in document order,
// the first the model's target, whose prediction the Result's existing calls
// keep meaning. Output.html: "targetField is a required attribute in case the
// model has multiple target fields"; an OutputField reads the prediction of
// the target its targetField names.
static const char* const TWO_TARGETS_PMML = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4">
  <Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" optype="continuous" dataType="double"/>
    <DataField name="z" optype="continuous" dataType="double"/>
  </DataDictionary>
  <RegressionModel functionName="regression">
    <MiningSchema>
      <MiningField name="x"/>
      <MiningField name="z" usageType="target"/>
      <MiningField name="y" usageType="predicted"/>
    </MiningSchema>
    <Output>
      <OutputField name="py" optype="continuous" dataType="double" targetField="y" feature="predictedValue"/>
      <OutputField name="pz" optype="continuous" dataType="double" targetField="z" feature="predictedValue"/>
    </Output>
    <RegressionTable intercept="1">
      <NumericPredictor name="x" coefficient="2"/>
    </RegressionTable>
  </RegressionModel>
</PMML>
)";

static const char* const CLASSIFIER_PMML = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4">
  <Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double"/>
    <DataField name="y" optype="categorical" dataType="string"><Value value="a"/><Value value="b"/></DataField>
  </DataDictionary>
  <TreeModel functionName="classification">
    <MiningSchema>
      <MiningField name="x"/>
      <MiningField name="y" usageType="target"/>
    </MiningSchema>
    <Output>
      <OutputField name="pa" optype="continuous" dataType="double" targetField="y" feature="probability" value="a"/>
    </Output>
    <Node>
      <True/>
      <ScoreDistribution value="a" recordCount="3"/>
      <ScoreDistribution value="b" recordCount="1"/>
      <Node score="a"><True/><ScoreDistribution value="a" recordCount="3"/><ScoreDistribution value="b" recordCount="1"/></Node>
    </Node>
  </TreeModel>
</PMML>
)";

static const char* const CLUSTERING_PMML = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML version="4.4" xmlns="http://www.dmg.org/PMML-4_4">
  <Header/>
  <DataDictionary>
    <DataField name="x" optype="continuous" dataType="double"/>
  </DataDictionary>
  <ClusteringModel functionName="clustering" modelClass="centerBased" numberOfClusters="2">
    <MiningSchema>
      <MiningField name="x"/>
    </MiningSchema>
    <ComparisonMeasure kind="distance"><euclidean/></ComparisonMeasure>
    <ClusteringField field="x" compareFunction="absDiff"/>
    <Cluster id="C1"><Array n="1" type="real">0.0</Array></Cluster>
    <Cluster id="C2"><Array n="1" type="real">10.0</Array></Cluster>
  </ClusteringModel>
</PMML>
)";

// The message of the std::out_of_range `call` throws, or a marker.
template <class Call>
static std::string out_of_range_message(Call call) {
  try {
    call();
  } catch (const std::out_of_range& e) {
    return e.what();
  } catch (...) {
    return "<not std::out_of_range>";
  }
  return "<returned>";
}

static void results_of_several_targets() {
  const std::vector<std::string> just_y{"y"};

  // A default-constructed Result names no target and knows none.
  const cpmml::Result none;
  CHECK(none.targets().empty());
  CHECK(out_of_range_message([&] { return none.target("y"); }) ==
        "cpmml::Result::target: \"y\" is not a target of the model (its targets: none)");

  // One target: targets() is it, target(it) is the Result itself.
  const cpmml::Model regression = cpmml::Model::from_buffer(std::string_view(MEMORY_PMML));
  CHECK(regression.target_names() == just_y);
  const cpmml::Result r = regression.evaluate(cpmml::Input{{"x", "2"}});
  CHECK(r.targets() == just_y);
  const cpmml::Result ry = r.target("y");
  CHECK(!ry.empty() && ry.as_string() == r.as_string() && ry.as_string() == "5.0" && ry.as_double() == 5.0);
  CHECK(ry.targets() == just_y);
  CHECK(out_of_range_message([&] { return r.target("x"); }) ==
        "cpmml::Result::target: \"x\" is not a target of the model (its targets: \"y\")");
  CHECK(out_of_range_message([&] { return r.target(""); }) != "<returned>");
  // A record without a prediction: the target's Result is as empty.
  const cpmml::Result missing = regression.evaluate(cpmml::Input{});
  CHECK(missing.empty() && missing.targets() == just_y && missing.target("y").empty());

  // A classification: the distribution and the outputs are the Result's.
  const cpmml::Model tree = cpmml::Model::from_buffer(std::string_view(CLASSIFIER_PMML));
  CHECK(tree.target_names() == just_y);
  const cpmml::Result c = tree.evaluate(cpmml::Input{{"x", "1"}});
  const cpmml::Result cy = c.target("y");
  CHECK(cy.as_string() == "a" && cy.as_string() == c.as_string());
  CHECK(cy.distribution() == c.distribution() && c.distribution().size() == 2);
  CHECK(cy.num_outputs() == c.num_outputs() && c.num_outputs().count("pa") == 1);

  // No target MiningField (a clustering model): no target, the prediction
  // (the cluster) is still the Result's.
  const cpmml::Model clustering = cpmml::Model::from_buffer(std::string_view(CLUSTERING_PMML));
  CHECK(clustering.target_names().empty());
  const cpmml::Result k = clustering.evaluate(cpmml::Input{{"x", "9"}});
  CHECK(!k.empty() && k.as_string() == "C2" && k.targets().empty());
  CHECK(out_of_range_message([&] { return k.target("x"); }) ==
        "cpmml::Result::target: \"x\" is not a target of the model (its targets: none)");

  // Two target MiningFields, z (usageType target) then y (predicted, its
  // PMML 4.0 name): document order, z the model's target. A RegressionModel
  // predicts one target, so y has no prediction, and its OutputField py has
  // no value (it reported z's before P6.48); output_name() is z's field.
  const cpmml::Model two = cpmml::Model::from_buffer(std::string_view(TWO_TARGETS_PMML));
  CHECK((two.target_names() == std::vector<std::string>{"z", "y"}));
  CHECK(two.output_name() == "pz");
  const cpmml::Result t = two.evaluate(cpmml::Input{{"x", "2"}});
  CHECK((t.targets() == std::vector<std::string>{"z", "y"}));
  CHECK(t.as_string() == "5.0" && t.target("z").as_string() == "5.0");
  const cpmml::Result ty = t.target("y");
  CHECK(ty.empty() && ty.as_string().empty() && ty.distribution().empty() && ty.targets().empty());
  CHECK(t.num_outputs().count("pz") == 1 && t.num_outputs().at("pz") == 5.0);
  CHECK(t.num_outputs().count("py") == 0);

  // A Result keeps its target names when the Model is gone.
  cpmml::Result kept;
  {
    const cpmml::Model scoped = cpmml::Model::from_buffer(std::string_view(TWO_TARGETS_PMML));
    kept = scoped.evaluate(cpmml::Input{{"x", "0"}});
  }
  CHECK((kept.targets() == std::vector<std::string>{"z", "y"}) && kept.target("z").as_string() == "1.0");

  // The Result of another target, as a model that predicts it fills it
  // (InternalScore::Targets::others): its prediction and distribution alone.
  auto score = std::make_shared<cpmml::InternalScore>(std::string("a"), std::unordered_map<std::string, double>{
                                                                            {"a", 0.75}, {"b", 0.25}});
  score->num_outputs["o"] = 1.0;
  score->targets = std::make_shared<cpmml::InternalScore::Targets>();
  score->targets->others.push_back(std::make_shared<cpmml::InternalScore>(
      std::string("q"), std::unordered_map<std::string, double>{{"q", 0.5}, {"r", 0.5}}));
  const std::vector<std::string> y123{"y1", "y2", "y3"};
  score->target_names = &y123;
  const cpmml::Result filled(score);
  const cpmml::Result y2 = filled.target("y2");
  CHECK(!y2.empty() && y2.as_string() == "q" && y2.distribution().at("q") == 0.5 && y2.num_outputs().empty());
  CHECK(y2.targets().empty());
  CHECK(filled.target("y1").as_string() == "a" && filled.target("y1").num_outputs().count("o") == 1);
  CHECK(filled.target("y3").empty());  // named, not predicted
  CHECK(out_of_range_message([&] { return filled.target("y4"); }) ==
        "cpmml::Result::target: \"y4\" is not a target of the model (its targets: \"y1\", \"y2\", \"y3\")");
}

// Design item P6.46 (B118, B117): a NeuralNetwork predicts every target
// MiningField, each from its own NeuralOutputs (NeuralNetwork.html: "the
// computed activation of the output neurons is compared with the normalized
// values of the corresponding target fields"), so Result::target(name) of
// its second target is that target's prediction and distribution, after its
// own Target. Expected values are JPMML 1.7.7's (probes
// p6q/p6_46_neuralnetwork_targets/probe/c_disp, r_resc).
static const char* const NEURAL_TWO_TARGETS_CLASSIFICATION = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary><DataField name="x" optype="continuous" dataType="double"/>
  <DataField name="y1" optype="categorical" dataType="string"><Value value="a"/><Value value="b"/></DataField>
  <DataField name="y2" optype="categorical" dataType="string"><Value value="a"/><Value value="b"/></DataField></DataDictionary>
  <NeuralNetwork functionName="classification" activationFunction="identity">
  <MiningSchema><MiningField name="x"/><MiningField name="y1" usageType="target"/><MiningField name="y2" usageType="target"/></MiningSchema>
  <Output><OutputField name="pv2" feature="predictedValue" targetField="y2" dataType="string"/></Output>
  <Targets><Target field="y2"><TargetValue value="a" displayValue="Y2-A" priorProbability="0.3"/><TargetValue value="b" displayValue="Y2-B" priorProbability="0.7"/></Target></Targets>
  <NeuralInputs><NeuralInput id="0"><DerivedField optype="continuous" dataType="double"><FieldRef field="x"/></DerivedField></NeuralInput></NeuralInputs>
  <NeuralLayer><Neuron id="1" bias="0"><Con from="0" weight="1"/></Neuron><Neuron id="2" bias="1"><Con from="0" weight="0"/></Neuron>
  <Neuron id="3" bias="0"><Con from="0" weight="-1"/></Neuron><Neuron id="4" bias="0.5"><Con from="0" weight="0"/></Neuron></NeuralLayer>
  <NeuralOutputs>
  <NeuralOutput outputNeuron="1"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="y1" value="a"/></DerivedField></NeuralOutput>
  <NeuralOutput outputNeuron="2"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="y1" value="b"/></DerivedField></NeuralOutput>
  <NeuralOutput outputNeuron="3"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="y2" value="a"/></DerivedField></NeuralOutput>
  <NeuralOutput outputNeuron="4"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="y2" value="b"/></DerivedField></NeuralOutput>
  </NeuralOutputs></NeuralNetwork></PMML>)";

static const char* const NEURAL_TWO_TARGETS_REGRESSION = R"(<?xml version="1.0" encoding="UTF-8"?>
<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>
  <DataDictionary><DataField name="x" optype="continuous" dataType="double"/><DataField name="y1" optype="continuous" dataType="double"/>
  <DataField name="y2" optype="continuous" dataType="double"/></DataDictionary>
  <NeuralNetwork functionName="regression" activationFunction="identity">
  <MiningSchema><MiningField name="x"/><MiningField name="y1" usageType="target"/><MiningField name="y2" usageType="target"/></MiningSchema>
  <Targets><Target field="y2" rescaleFactor="10" rescaleConstant="1"/><Target field="y1" rescaleFactor="2"/></Targets>
  <NeuralInputs><NeuralInput id="0"><DerivedField optype="continuous" dataType="double"><FieldRef field="x"/></DerivedField></NeuralInput></NeuralInputs>
  <NeuralLayer><Neuron id="1" bias="0"><Con from="0" weight="1"/></Neuron><Neuron id="2" bias="1"><Con from="0" weight="2"/></Neuron></NeuralLayer>
  <NeuralOutputs>
  <NeuralOutput outputNeuron="2"><DerivedField optype="continuous" dataType="double"><FieldRef field="y2"/></DerivedField></NeuralOutput>
  <NeuralOutput outputNeuron="1"><DerivedField optype="continuous" dataType="double"><FieldRef field="y1"/></DerivedField></NeuralOutput>
  </NeuralOutputs></NeuralNetwork></PMML>)";

static void neural_network_target_results() {
  const std::vector<std::string> y12{"y1", "y2"};
  const cpmml::Model classification = cpmml::Model::from_buffer(std::string_view(NEURAL_TWO_TARGETS_CLASSIFICATION));
  CHECK(classification.target_names() == y12);
  const cpmml::Result c = classification.evaluate(cpmml::Input{{"x", "2"}});  // y1 (2, 1): a; y2 (-2, 0.5): b
  CHECK(c.targets() == y12 && c.as_string() == "a" && c.target("y1").as_string() == "a");
  CHECK(c.distribution().size() == 2 && c.distribution().at("a") == 2.0 && c.distribution().at("b") == 1.0);
  const cpmml::Result c2 = c.target("y2");
  CHECK(!c2.empty() && c2.as_string() == "Y2-B");  // its Target's displayValue, as the model target's would be
  CHECK(c2.distribution().size() == 2 && c2.distribution().at("a") == -2.0 && c2.distribution().at("b") == 0.5);
  CHECK(c2.num_outputs().empty() && c2.str_outputs().empty() && c2.targets().empty());
  CHECK(c.str_outputs().count("pv2") == 1 && c.str_outputs().at("pv2") == "b");  // the raw class
  // No activations (x missing): y1 has no prediction, y2 its Target's priors.
  const cpmml::Result none = classification.evaluate(cpmml::Input{});
  CHECK(none.empty() && none.target("y1").empty());
  const cpmml::Result none2 = none.target("y2");
  CHECK(!none2.empty() && none2.as_string() == "Y2-B" && none2.distribution().at("b") == 0.7);

  const cpmml::Model regression = cpmml::Model::from_buffer(std::string_view(NEURAL_TWO_TARGETS_REGRESSION));
  CHECK(regression.target_names() == y12);
  const cpmml::Result r = regression.evaluate(cpmml::Input{{"x", "2"}});  // y1 = 2 * 2; y2 = 10 * 5 + 1
  CHECK(r.as_string() == "4.0" && r.as_double() == 4.0);
  CHECK(r.target("y2").as_string() == "51.0" && r.target("y2").as_double() == 51.0);
  CHECK(regression.evaluate(cpmml::Input{{"x", "-1"}}).target("y2").as_double() == -9.0);
  CHECK(regression.evaluate(cpmml::Input{}).target("y2").empty());
  CHECK(out_of_range_message([&] { return r.target("x"); }) ==
        "cpmml::Result::target: \"x\" is not a target of the model (its targets: \"y1\", \"y2\")");
}

// Design item P6.50 (B129, D105): a MiningModel with several target
// MiningFields whose selectFirst, selectAll or modelChain segments predict
// different ones gives each target the predictions of the segments that
// predict it (bind::segment_target_positions). MultipleModels.html:
// selectFirst "Simply use the first model for which the predicate in the
// Segment evaluates to true"; modelChain "The results provided from a
// modelChain MiningModel are the results from the last Segment executed";
// "For the first seven combination methods the models in all segments must
// have the same target variable".
static std::string mm_segment(const std::string& predicate, const std::string& model) {
  return "<Segment>" + predicate + model + "</Segment>";
}

// A RegressionModel over x (or `input`) with the target MiningFields
// `targets`: intercept + coefficient * input, and `output`.
static std::string mm_regression(const std::vector<std::string>& targets, const std::string& intercept,
                                 const std::string& coefficient, const std::string& output = "",
                                 const std::string& input = "x") {
  std::string mining = "<MiningField name=\"" + input + "\"/>";
  for (const auto& t : targets) mining += "<MiningField name=\"" + t + "\" usageType=\"target\"/>";
  return "<RegressionModel functionName=\"regression\"><MiningSchema>" + mining + "</MiningSchema>" + output +
         "<RegressionTable intercept=\"" + intercept + "\"><NumericPredictor name=\"" + input +
         "\" coefficient=\"" + coefficient + "\"/></RegressionTable></RegressionModel>";
}

static std::string mm_model(const std::string& method, const std::vector<std::string>& targets,
                            const std::string& segments, const std::string& segmentation_attributes = "") {
  std::string mining = "<MiningField name=\"x\"/><MiningField name=\"w\"/>";
  for (const auto& t : targets) mining += "<MiningField name=\"" + t + "\" usageType=\"target\"/>";
  return "<MiningModel functionName=\"regression\"><MiningSchema>" + mining +
         "</MiningSchema><Segmentation multipleModelMethod=\"" + method + "\"" + segmentation_attributes + ">" +
         segments + "</Segmentation></MiningModel>";
}

static std::string mm_document(const std::string& model) {
  return "<?xml version=\"1.0\" encoding=\"UTF-8\"?><PMML xmlns=\"http://www.dmg.org/PMML-4_4\" version=\"4.4\">"
         "<Header/><DataDictionary><DataField name=\"x\" optype=\"continuous\" dataType=\"double\"/>"
         "<DataField name=\"y\" optype=\"continuous\" dataType=\"double\"/>"
         "<DataField name=\"z\" optype=\"continuous\" dataType=\"double\"/>"
         "<DataField name=\"w\" optype=\"continuous\" dataType=\"double\"/></DataDictionary>" +
         model + "</PMML>";
}

static void mining_model_target_results() {
  const std::string neg = "<SimplePredicate field=\"x\" operator=\"lessThan\" value=\"0\"/>";
  const std::string pos = "<SimplePredicate field=\"x\" operator=\"greaterOrEqual\" value=\"0\"/>";
  const std::string all = "<True/>";
  const std::vector<std::string> yz{"y", "z"};
  const auto load = [](const std::string& model) { return cpmml::Model::from_buffer(mm_document(model)); };
  const auto at = [](const cpmml::Model& model, const std::string& x) {
    return model.evaluate(cpmml::Input{{"x", x}});
  };
  // y = 2x + 1 for x < 0; z = 10x + 5 for x >= 0.
  const std::string y_then_z =
      mm_segment(neg, mm_regression({"y"}, "1", "2")) + mm_segment(pos, mm_regression({"z"}, "5", "10"));

  // selectFirst: the selected segment predicts the target it names.
  const cpmml::Model first = load(mm_model("selectFirst", yz, y_then_z));
  CHECK(first.target_names() == yz);
  const cpmml::Result f1 = at(first, "-1");
  CHECK(f1.targets() == yz && f1.as_double() == -1.0 && f1.target("y").as_double() == -1.0 && f1.target("z").empty());
  const cpmml::Result f2 = at(first, "2");
  CHECK(f2.empty() && f2.target("y").empty());
  CHECK(!f2.target("z").empty() && f2.target("z").as_double() == 25.0 && f2.target("z").as_string() == "25.0");
  CHECK(f2.target("z").targets().empty() && f2.target("z").num_outputs().empty());
  CHECK(out_of_range_message([&] { return f2.target("w"); }) ==
        "cpmml::Result::target: \"w\" is not a target of the model (its targets: \"y\", \"z\")");

  // The same MiningModel with z its first target: z is the model's target.
  const cpmml::Model first_z = load(mm_model("selectFirst", {"z", "y"}, y_then_z));
  CHECK(at(first_z, "-1").empty() && at(first_z, "-1").target("y").as_double() == -1.0);
  CHECK(at(first_z, "2").as_double() == 25.0 && at(first_z, "2").target("y").empty());

  // A segment without a target MiningField, or whose target the MiningModel
  // does not list as one, predicts the MiningModel's target, as before.
  const cpmml::Model undeclared = load(mm_model(
      "selectFirst", yz, mm_segment(neg, mm_regression({}, "1", "2")) + mm_segment(pos, mm_regression({"w"}, "5", "10"))));
  CHECK(at(undeclared, "-1").as_double() == -1.0 && at(undeclared, "-1").target("z").empty());
  CHECK(at(undeclared, "2").as_double() == 25.0 && at(undeclared, "2").target("z").empty());

  // A segment with the targets z then y predicts z (a RegressionModel
  // predicts its first target only): y has none.
  const cpmml::Model two = load(mm_model("selectFirst", yz, mm_segment(all, mm_regression({"z", "y"}, "5", "10"))));
  CHECK(at(two, "2").empty() && at(two, "2").target("z").as_double() == 25.0);

  // A nested MiningModel with the targets z then y: each of its predictions
  // goes to the target it names.
  const cpmml::Model nested = load(mm_model("selectFirst", yz, mm_segment(all, mm_model("selectFirst", {"z", "y"}, y_then_z))));
  CHECK(at(nested, "-1").as_double() == -1.0 && at(nested, "-1").target("z").empty());
  CHECK(at(nested, "2").empty() && at(nested, "2").target("z").as_double() == 25.0);

  // A name match wins over the "counts as the MiningModel's target" rule: a
  // nested MiningModel with the targets w, y (w = 2x + 1 for x < 0, else
  // y = 10x + 5) under a MiningModel with the targets y, z gives y its y
  // prediction and w none (JPMML 1.7.7: x = 2, y 25.0; x = -1, w -1.0 and y
  // N/A), not its w prediction relabelled as y.
  const std::string w_then_y =
      "<MiningModel functionName=\"regression\"><MiningSchema><MiningField name=\"x\"/>"
      "<MiningField name=\"w\" usageType=\"target\"/><MiningField name=\"y\" usageType=\"target\"/>"
      "</MiningSchema><Segmentation multipleModelMethod=\"selectFirst\">" +
      mm_segment(neg, mm_regression({"w"}, "1", "2")) + mm_segment(all, mm_regression({"y"}, "5", "10")) +
      "</Segmentation></MiningModel>";
  const cpmml::Model by_name = load(mm_model(
      "selectFirst", yz,
      mm_segment("<SimplePredicate field=\"x\" operator=\"lessThan\" value=\"10\"/>", w_then_y) +
          mm_segment(all, mm_regression({"z"}, "0", "3"))));
  CHECK(at(by_name, "2").as_double() == 25.0 && at(by_name, "2").target("y").as_double() == 25.0 &&
        at(by_name, "2").target("z").empty());
  CHECK(at(by_name, "-1").empty() && at(by_name, "-1").target("y").empty() && at(by_name, "-1").target("z").empty());
  CHECK(at(by_name, "20").empty() && at(by_name, "20").target("z").as_double() == 60.0);

  // selectAll: each target is the collection of the predictions of the
  // selected segments that predict it; "[]" when none does.
  const cpmml::Model every = load(mm_model(
      "selectAll", yz,
      mm_segment(all, mm_regression({"y"}, "1", "2")) +
          mm_segment("<SimplePredicate field=\"x\" operator=\"lessThan\" value=\"5\"/>", mm_regression({"z"}, "5", "10")) +
          mm_segment(all, mm_regression({"y"}, "0", "3"))));
  CHECK(at(every, "2").as_string() == "[5.0, 6.0]" && at(every, "2").target("z").as_string() == "[25.0]");
  CHECK(at(every, "7").as_string() == "[15.0, 21.0]" && at(every, "7").target("z").as_string() == "[]");
  // returnMissing: one selected segment without a prediction voids every target.
  const cpmml::Model every_or_none = load(mm_model(
      "selectAll", yz,
      mm_segment(all, mm_regression({"y"}, "1", "2")) + mm_segment(all, mm_regression({"z"}, "5", "10", "", "w")),
      " missingPredictionTreatment=\"returnMissing\""));
  CHECK(at(every_or_none, "2").empty() && at(every_or_none, "2").target("z").empty());
  CHECK(every_or_none.evaluate(cpmml::Input{{"x", "2"}, {"w", "1"}}).target("z").as_string() == "[15.0]");

  // modelChain: the last executed segment predicts the target it names; an
  // earlier step's prediction reaches the next steps through its OutputField.
  const std::string oz = "<Output><OutputField name=\"oz\" optype=\"continuous\" dataType=\"double\" "
                         "feature=\"predictedValue\"/></Output>";
  const cpmml::Model chain = load(mm_model(
      "modelChain", yz,
      mm_segment(all, mm_regression({"z"}, "5", "10", oz)) +
          mm_segment("<SimplePredicate field=\"x\" operator=\"greaterThan\" value=\"0\"/>",
                     mm_regression({"y"}, "0", "0.2", "", "oz"))));
  CHECK(at(chain, "2").as_double() == 5.0 && at(chain, "2").target("z").empty());
  CHECK(at(chain, "-1").empty() && at(chain, "-1").target("z").as_double() == -5.0);
  // The segment last in the document deciding: z = 10 oy + 5, oy = 2x + 1.
  const std::string oy = "<Output><OutputField name=\"oy\" optype=\"continuous\" dataType=\"double\" "
                         "feature=\"predictedValue\"/></Output>";
  const cpmml::Model chain_z = load(mm_model(
      "modelChain", yz,
      mm_segment(all, mm_regression({"y"}, "1", "2", oy)) +
          mm_segment("<SimplePredicate field=\"x\" operator=\"greaterThan\" value=\"0\"/>",
                     mm_regression({"z"}, "5", "10", "", "oy"))));
  CHECK(at(chain_z, "2").empty() && at(chain_z, "2").target("z").as_double() == 55.0);
  CHECK(at(chain_z, "-1").as_double() == -1.0 && at(chain_z, "-1").target("z").empty());

  // An aggregating method combines every segment's prediction as one
  // target's: segments predicting different targets are a load error
  // (P6.56, decision (23a): binder E-SEGMENT-TARGETS-DIFFER; it was P6.50's
  // warning, and the sum gave y 30.0 and z no value).
  bool refused = false;
  try {
    (void)load(mm_model(
        "sum", yz, mm_segment(all, mm_regression({"y"}, "1", "2")) + mm_segment(all, mm_regression({"z"}, "5", "10"))));
  } catch (const cpmml::ParsingException& e) {
    refused = std::string(e.what()).find("E-SEGMENT-TARGETS-DIFFER") != std::string::npos;
  }
  CHECK(refused);

  // One target MiningField: every segment's prediction is the model's, as before.
  const cpmml::Model single = load(mm_model("selectFirst", {"y"}, y_then_z));
  CHECK(single.target_names() == std::vector<std::string>{"y"} && at(single, "2").as_double() == 25.0);
}

// Design item P6.57 (decisions (23c), (23d), decided 2026-11-28 after the
// P6.50/P6.53 redos; B133, B134, B135; D109, D110). (23c) A MiningModel's
// own Target of one of its other targets applies to that target's
// prediction as the model target's Target does (Targets.html: min, max,
// rescaleFactor, rescaleConstant and castInteger transform "the predicted
// value"; priorProbability "is used if the prediction logic itself did not
// produce a result", "The attribute defaultValue is the counterpart of prior
// probabilities for continuous fields"); a Target the engine cannot build is
// refused at load as the model target's (P6.59, decisions (24c), (24d)). (23d) A
// selectAll target whose collection has no entry takes its Target's priors
// or defaultValue as its value; a collection with entries is no predicted
// value and is not transformed (B135: it failed every record).
static std::string with_targets(std::string model, const std::string& targets) {
  const std::size_t at = model.find("</MiningSchema>");
  return model.insert(at + std::string("</MiningSchema>").size(), "<Targets>" + targets + "</Targets>");
}

// Design item P6.59 (decision (24b), decided 2026-11-28 after P6.58; B136):
// a segment RegressionModel's target is ordinal by its own target
// MiningField's optype, else its DataField's, at load as in the binder's
// report (bind::target_data_optype): the enclosing MiningModel's MiningField
// optype does not apply. Regression.html, Valid combinations:
// "classification with an ordinal target logit, probit, cauchit, cloglog,
// loglog, none >1"; "classification other any ERROR" (P6.56, decision (23a):
// a load error).
static std::string segment_logit_document(const std::string& data_optype, const std::string& outer_optype) {
  std::string tables;
  for (const char* t : {"a", "b", "c"})
    tables += std::string("<RegressionTable intercept=\"0\" targetCategory=\"") + t +
              "\"><NumericPredictor name=\"x\" coefficient=\"1\"/></RegressionTable>";
  return "<?xml version=\"1.0\" encoding=\"UTF-8\"?><PMML xmlns=\"http://www.dmg.org/PMML-4_4\" version=\"4.4\">"
         "<Header/><DataDictionary><DataField name=\"x\" optype=\"continuous\" dataType=\"double\"/>"
         "<DataField name=\"y\" optype=\"" +
         data_optype +
         "\" dataType=\"string\"><Value value=\"a\"/><Value value=\"b\"/><Value value=\"c\"/></DataField>"
         "</DataDictionary><MiningModel functionName=\"classification\"><MiningSchema><MiningField name=\"x\"/>"
         "<MiningField name=\"y\" usageType=\"target\" optype=\"" +
         outer_optype +
         "\"/></MiningSchema><Segmentation multipleModelMethod=\"selectFirst\"><Segment><True/>"
         "<RegressionModel functionName=\"classification\" normalizationMethod=\"logit\"><MiningSchema>"
         "<MiningField name=\"x\"/><MiningField name=\"y\" usageType=\"target\"/></MiningSchema>" +
         tables + "</RegressionModel></Segment></Segmentation></MiningModel></PMML>";
}

static void segment_target_optype() {
  // An ordinal DataField under a MiningModel MiningField optype categorical:
  // the segment's target is ordinal, so the document loads and scores the
  // cumulative logit (F(x) at x = 0: P(a) 0.5).
  const cpmml::Model ordinal = cpmml::Model::from_buffer(segment_logit_document("ordinal", "categorical"));
  const cpmml::Result r = ordinal.evaluate(cpmml::Input{{"x", "0"}});
  CHECK(r.as_string() == "a");
  // A categorical DataField under a MiningModel MiningField optype ordinal:
  // the segment's target is categorical, so the document is refused.
  std::string refused;
  try {
    (void)cpmml::Model::from_buffer(segment_logit_document("categorical", "ordinal"));
  } catch (const cpmml::ParsingException& e) {
    refused = e.what();
  }
  CHECK(refused.find("E-NORMALIZATION-LINK-CATEGORICAL") != std::string::npos);
}

static void mining_model_own_targets() {
  const std::string neg = "<SimplePredicate field=\"x\" operator=\"lessThan\" value=\"0\"/>";
  const std::string pos = "<SimplePredicate field=\"x\" operator=\"greaterOrEqual\" value=\"0\"/>";
  const std::string all = "<True/>";
  const std::vector<std::string> yz{"y", "z"};
  const auto load = [](const std::string& model) { return cpmml::Model::from_buffer(mm_document(model)); };
  const auto at = [](const cpmml::Model& model, const std::string& x) {
    return x.empty() ? model.evaluate(cpmml::Input{}) : model.evaluate(cpmml::Input{{"x", x}});
  };
  // y = 2x + 1 for x < 0; z = 10x + 5 for x >= 0.
  const std::string y_then_z =
      mm_segment(neg, mm_regression({"y"}, "1", "2")) + mm_segment(pos, mm_regression({"z"}, "5", "10"));
  const std::string z_target = "<Target field=\"z\" rescaleFactor=\"3\"><TargetValue defaultValue=\"7\"/></Target>";

  // (23c) selectFirst: z's prediction rescaled, its defaultValue (rescaled)
  // when the deciding segment predicts y or none is selected (x missing).
  const cpmml::Model first = load(with_targets(mm_model("selectFirst", yz, y_then_z), z_target));
  CHECK(at(first, "2").empty() && at(first, "2").target("z").as_string() == "75.0");
  CHECK(at(first, "-1").as_double() == -1.0 && at(first, "-1").target("z").as_string() == "21.0");
  CHECK(at(first, "").empty() && at(first, "").target("z").as_double() == 21.0);
  // modelChain: the last executed segment's prediction, the same way.
  const cpmml::Model chain = load(with_targets(mm_model("modelChain", yz, y_then_z), z_target));
  CHECK(at(chain, "2").target("z").as_double() == 75.0 && at(chain, "-1").target("z").as_double() == 21.0);
  // An aggregating method: no segment predicts z, so its defaultValue.
  const cpmml::Model average = load(with_targets(
      mm_model("average", yz,
               mm_segment(all, mm_regression({"y"}, "1", "2")) + mm_segment(all, mm_regression({"y"}, "0", "4"))),
      z_target));
  CHECK(at(average, "1").as_double() == 3.5 && at(average, "1").target("z").as_double() == 21.0);
  // A nested MiningModel applies its own Target of z; the outer one does
  // not have one, so z is the nested one's.
  const cpmml::Model nested =
      load(mm_model("selectFirst", yz, mm_segment(all, with_targets(mm_model("selectFirst", yz, y_then_z), z_target))));
  CHECK(at(nested, "2").target("z").as_double() == 75.0 && at(nested, "-1").target("z").as_double() == 21.0);

  // Design item P6.59 (decisions (24c), (24d), decided 2026-11-28 after
  // P6.58): a Target of z that the engine's Target constructor refuses (an
  // attribute not of its pmml-4-4.xsd type; two TargetValues of one class,
  // E-KEY-DUPLICATE naming both) is refused at load exactly as the model
  // target y's Target is in the same case: the same message, but for the
  // field it names. (P6.57 left it unapplied, so the document loaded and z
  // was the segment's.)
  const auto refusal = [&](const std::string& field, const std::string& attributes, const std::string& values) {
    try {
      (void)load(with_targets(mm_model("selectFirst", yz, y_then_z),
                              "<Target field=\"" + field + "\" " + attributes + ">" + values + "</Target>"));
    } catch (const cpmml::ParsingException& e) {
      return std::string(e.what());
    }
    return std::string();
  };
  for (const auto& [attributes, values] :
       std::vector<std::pair<std::string, std::string>>{{"castInteger=\"bogus\"", ""},
                                                        {"min=\"abc\"", ""},
                                                        {"max=\"abc\"", ""},
                                                        {"rescaleFactor=\"abc\"", ""},
                                                        {"rescaleConstant=\"abc\"", ""},
                                                        {"", "<TargetValue defaultValue=\"abc\"/>"},
                                                        {"", "<TargetValue value=\"1\" priorProbability=\"abc\"/>"}}) {
    const std::string first = refusal("y", attributes, values), second = refusal("z", attributes, values);
    CHECK(!first.empty() && first == second);
  }
  {
    const std::string values = "<TargetValue value=\"1\" defaultValue=\"7\"/><TargetValue value=\"1.0\"/>";
    const std::string first = refusal("y", "rescaleFactor=\"3\"", values);
    const std::string second = refusal("z", "rescaleFactor=\"3\"", values);
    CHECK(first.find("E-KEY-DUPLICATE: Targets: Target \"y\" TargetValues 1 and 2 name class \"1\" twice (written "
                     "\"1\" and \"1.0\")") != std::string::npos);
    CHECK(second.find("E-KEY-DUPLICATE: Targets: Target \"z\" TargetValues 1 and 2 name class \"1\" twice (written "
                      "\"1\" and \"1.0\")") != std::string::npos);
  }
  // The same for a classification MiningModel's second target d: one class
  // twice, and two texts that read as one class ("a" and "a " of a
  // categorical string target, P6.28).
  {
    const auto classification = [](const std::string& field, const std::string& values) {
      const auto tree = [](const std::string& target) {
        return "<TreeModel functionName=\"classification\"><MiningSchema><MiningField name=\"x\"/><MiningField "
               "name=\"" +
               target +
               "\" usageType=\"target\"/></MiningSchema><Node score=\"a\"><True/><ScoreDistribution value=\"a\" "
               "recordCount=\"3\"/><ScoreDistribution value=\"b\" recordCount=\"1\"/></Node></TreeModel>";
      };
      const std::string doc =
          "<?xml version=\"1.0\" encoding=\"UTF-8\"?><PMML xmlns=\"http://www.dmg.org/PMML-4_4\" version=\"4.4\">"
          "<Header/><DataDictionary><DataField name=\"x\" optype=\"continuous\" dataType=\"double\"/>"
          "<DataField name=\"c\" optype=\"categorical\" dataType=\"string\"><Value value=\"a\"/><Value "
          "value=\"b\"/></DataField><DataField name=\"d\" optype=\"categorical\" dataType=\"string\"><Value "
          "value=\"a\"/><Value value=\"b\"/></DataField></DataDictionary><MiningModel "
          "functionName=\"classification\"><MiningSchema><MiningField name=\"x\"/><MiningField name=\"c\" "
          "usageType=\"target\"/><MiningField name=\"d\" usageType=\"target\"/></MiningSchema><Targets><Target "
          "field=\"" +
          field + "\">" + values +
          "</Target></Targets><Segmentation multipleModelMethod=\"selectFirst\"><Segment><SimplePredicate "
          "field=\"x\" operator=\"lessThan\" value=\"0\"/>" +
          tree("c") + "</Segment><Segment><True/>" + tree("d") + "</Segment></Segmentation></MiningModel></PMML>";
      try {
        (void)cpmml::Model::from_buffer(doc);
      } catch (const cpmml::ParsingException& e) {
        return std::string(e.what());
      }
      return std::string();
    };
    const std::string twice =
        "<TargetValue value=\"a\" priorProbability=\"0.4\"/><TargetValue value=\"a\" priorProbability=\"0.6\"/>";
    CHECK(classification("c", twice)
              .find("E-KEY-DUPLICATE: Targets: Target \"c\" TargetValues 1 and 2 name class "
                    "\"a\" twice") != std::string::npos);
    CHECK(classification("d", twice)
              .find("E-KEY-DUPLICATE: Targets: Target \"d\" TargetValues 1 and 2 name class "
                    "\"a\" twice") != std::string::npos);
    const std::string merged =
        "<TargetValue value=\"a\" priorProbability=\"0.4\"/><TargetValue value=\"a \" priorProbability=\"0.6\"/>";
    const std::string first = classification("c", merged), second = classification("d", merged);
    CHECK(first.find("E-KEY-DUPLICATE: TargetValue \"a \" and \"a\" of the TargetValues of a Target") !=
              std::string::npos &&
          first == second);
    // Their well-formed Target loads (the selected segment predicts d at x = 1).
    CHECK(classification("d",
                         "<TargetValue value=\"a\" priorProbability=\"0.2\"/><TargetValue value=\"b\" "
                         "priorProbability=\"0.8\"/>")
              .empty());
  }
  // A Target naming a field the MiningModel does not predict (w, an input)
  // is not applied (P6.42 (16a)).
  const cpmml::Model input =
      load(with_targets(mm_model("selectFirst", yz, y_then_z), "<Target field=\"w\" rescaleFactor=\"3\"/>"));
  CHECK(at(input, "2").target("z").as_double() == 25.0 && at(input, "-1").as_double() == -1.0);

  // The prediction after z's Target is written as z's dataType writes it
  // (InternalModel::present_as): an integer z, castInteger round, "4", not
  // "4.0" (at x = 0.2 the segment predicts z = 10x + 5 = 7; 0.5 * 7 = 3.5 -> 4).
  {
    std::string doc = mm_document(with_targets(mm_model("selectFirst", yz, y_then_z),
                                               "<Target field=\"z\" rescaleFactor=\"0.5\" castInteger=\"round\"/>"));
    const std::string z_double = "<DataField name=\"z\" optype=\"continuous\" dataType=\"double\"/>";
    doc.replace(doc.find(z_double), z_double.size(),
                "<DataField name=\"z\" optype=\"continuous\" dataType=\"integer\"/>");
    const cpmml::Model integer = cpmml::Model::from_buffer(doc);
    CHECK(at(integer, "0.2").target("z").as_string() == "4");
  }

  // (23d) selectAll: an empty collection takes the Target's defaultValue
  // (rescaled), a collection with entries stays as it is.
  const std::string yz_targets =
      "<Target field=\"y\" rescaleFactor=\"2\"><TargetValue defaultValue=\"7\"/></Target>"
      "<Target field=\"z\"><TargetValue defaultValue=\"8\"/></Target>";
  const cpmml::Model every = load(with_targets(mm_model("selectAll", yz, y_then_z), yz_targets));
  CHECK(at(every, "-1").as_string() == "[-1.0]" && at(every, "-1").target("z").as_string() == "8.0");
  CHECK(at(every, "2").as_string() == "14.0" && at(every, "2").target("z").as_string() == "[25.0]");
  CHECK(at(every, "").as_string() == "14.0" && at(every, "").target("z").as_string() == "8.0");
  // Without a defaultValue an empty collection stays "[]"; the rescale is
  // not applied to a collection (it failed every record, B135).
  const cpmml::Model rescaled =
      load(with_targets(mm_model("selectAll", {"y"}, mm_segment(neg, mm_regression({"y"}, "1", "2"))),
                        "<Target field=\"y\" rescaleFactor=\"2\"/>"));
  CHECK(at(rescaled, "-1").as_string() == "[-1.0]" && at(rescaled, "2").as_string() == "[]");
  // A nested selectAll MiningModel with a defaultValue under a selectAll:
  // the nested one's empty collection is its defaultValue, an entry of the
  // outer collection (Segment::predict, predict_raw).
  const cpmml::Model inner = load(mm_model(
      "selectAll", {"y"},
      mm_segment(all, with_targets(mm_model("selectAll", {"y"}, mm_segment(neg, mm_regression({"y"}, "1", "2"))),
                                   "<Target field=\"y\"><TargetValue defaultValue=\"7\"/></Target>"))));
  CHECK(at(inner, "2").as_string() == "[7.0]" && at(inner, "-1").as_string() == "[[-1.0]]");
}

// Design item P6.49: PMML elements by namespace, not by prefix
// (utils/xml_namespace.h). Namespaces in XML 1.0 §1: an element's name is "a
// pair consisting of a namespace name and a local name"; §6.2: "A default
// namespace declaration applies to all unprefixed element names within its
// scope"; "The namespace name for an unprefixed attribute name always has no
// value"; GeneralStructure.html: "PMML cannot be mixed with content of a
// different namespace" (pmml-4-4.xsd: other elements in Extension and row
// only).
static std::string replace_once(std::string text, const std::string& from, const std::string& to) {
  const std::size_t at = text.find(from);
  if (at == std::string::npos) throw std::logic_error("replace_once: \"" + from + "\" not found");
  return text.replace(at, from.size(), to);
}

// Every element of MEMORY_PMML prefixed `p`, bound to `uri` on the root.
static std::string prefixed_memory_pmml(const std::string& p, const std::string& uri) {
  const std::string xml = MEMORY_PMML;
  std::string out;
  for (std::size_t i = 0; i < xml.size(); i++) {
    out += xml[i];
    if (xml[i] != '<' || xml[i + 1] == '?' || xml[i + 1] == '!') continue;
    if (xml[i + 1] == '/') {
      out += '/';
      i++;
    }
    out += p + ":";
  }
  return replace_once(out, "xmlns=\"http://www.dmg.org/PMML-4_4\"", "xmlns:" + p + "=\"" + uri + "\"");
}

static void namespace_prefixed_documents() {
  const auto loads_as_memory_pmml = [](const std::string& doc, const char* what) {
    try {
      const cpmml::Model model = cpmml::Model::from_buffer(doc);
      if (predicted(model, "3") != 7.0 || model.output_name() != "y") {
        std::cerr << "FAIL " << what << ": not MEMORY_PMML's prediction\n";
        ++failures;
      }
    } catch (const std::exception& e) {
      std::cerr << "FAIL " << what << ": " << e.what() << "\n";
      ++failures;
    }
  };
  const std::string xml = MEMORY_PMML;
  loads_as_memory_pmml(prefixed_memory_pmml("p", "http://www.dmg.org/PMML-4_4"), "prefix p");
  loads_as_memory_pmml(prefixed_memory_pmml("pmml", "http://www.dmg.org/PMML-3_2"), "PMML 3.2 namespace");
  loads_as_memory_pmml(prefixed_memory_pmml("p", "https://www.dmg.org/PMML-4_4"), "https namespace");
  // Two PMML namespaces in one document (JPMML 1.7.7 refuses it,
  // IllegalStateException in PMMLFilter.updateSource; D97).
  loads_as_memory_pmml(replace_once(prefixed_memory_pmml("p", "http://www.dmg.org/PMML-4_4"), "<p:RegressionModel ",
                                    "<p:RegressionModel xmlns:p=\"http://www.dmg.org/PMML-4_3\" "),
                       "two PMML namespaces");
  // The default namespace re-declared on an inner element, and a second
  // prefix bound to it.
  loads_as_memory_pmml(
      replace_once(replace_once(prefixed_memory_pmml("p", "http://www.dmg.org/PMML-4_4"), "<p:DataDictionary>",
                                "<DataDictionary xmlns=\"http://www.dmg.org/PMML-4_4\">"),
                   "</p:DataDictionary>", "</DataDictionary>"),
      "default namespace re-declared");
  loads_as_memory_pmml(
      replace_once(replace_once(xml, "<MiningSchema>", "<q:MiningSchema xmlns:q=\"http://www.dmg.org/PMML-4_4\">"),
                   "</MiningSchema>", "</q:MiningSchema>"),
      "a second prefix");
  // A prolog with a comment, a PI and a document type declaration whose
  // internal subset holds '>' and quotes; a comment after the root.
  loads_as_memory_pmml(replace_once(prefixed_memory_pmml("p", "http://www.dmg.org/PMML-4_4"), "<p:PMML",
                                    "<!-- c: <p:x> --><?pi a:b?><!DOCTYPE p:PMML [ <!ENTITY e \"a>b\"> "
                                    "<!-- ]> --> ]>\n<p:PMML") +
                           "<!-- p:y -->",
                       "prolog");
  // Elements of another namespace, or with an undeclared prefix, outside an
  // Extension are ignored with everything in them; in an Extension they are
  // Extension content.
  const std::string with_prefix = prefixed_memory_pmml("p", "http://www.dmg.org/PMML-4_4");
  loads_as_memory_pmml(replace_once(with_prefix, "<p:NumericPredictor ",
                                    "<x:NumericPredictor xmlns:x=\"urn:example:x\" name=\"x\" coefficient=\"100\"/>"
                                    "<z:NumericPredictor name=\"x\" coefficient=\"100\"/><p:NumericPredictor "),
                       "foreign NumericPredictor");
  loads_as_memory_pmml(replace_once(with_prefix, "<p:RegressionModel ",
                                    "<x:RegressionModel xmlns:x=\"urn:example:x\" functionName=\"regression\">"
                                    "<p:MiningSchema/></x:RegressionModel><p:RegressionModel "),
                       "foreign model element");
  loads_as_memory_pmml(replace_once(with_prefix, "<p:Header/>",
                                    "<p:Header><p:Extension><x:Header xmlns:x=\"urn:example:x\"/>"
                                    "<RegressionModel xmlns=\"urn:example:y\"/></p:Extension></p:Header>"),
                       "foreign elements in an Extension");
  // A prefixed attribute is not a PMML attribute, whatever its namespace.
  loads_as_memory_pmml(replace_once(with_prefix, "coefficient=\"2\"", "p:coefficient=\"100\" coefficient=\"2\""),
                       "prefixed attribute beside the attribute");
  CHECK(parsing_error([&] {
          cpmml::Model::from_buffer(replace_once(with_prefix, "coefficient=\"2\"", "p:coefficient=\"2\""));
        }) == "NumericPredictor: required attribute coefficient is missing");
  // An InlineTable row's columns are looked up by the name the column
  // attribute gives: a column of another namespace keeps its name (JPMML's
  // data: columns), one in the PMML namespace loses its prefix.
  {
    const std::string mapped = replace_once(
        replace_once(replace_once(with_prefix, "<p:DataField name=\"x\" optype=\"continuous\" dataType=\"double\"/>",
                                  "<p:DataField name=\"s\" optype=\"categorical\" dataType=\"string\"/>"),
                     "<p:MiningField name=\"x\"/>", "<p:MiningField name=\"s\"/>"),
        "</p:MiningSchema>",
        "</p:MiningSchema><p:LocalTransformations><p:DerivedField name=\"x\" optype=\"continuous\" "
        "dataType=\"double\"><p:MapValues outputColumn=\"data:out\" dataType=\"double\"><p:FieldColumnPair "
        "field=\"s\" column=\"in\"/><p:InlineTable xmlns:data=\"http://jpmml.org/jpmml-model/InlineTable\">"
        "<p:row><p:in>a</p:in><data:out>3</data:out></p:row><p:row><p:in>b</p:in><data:out>1</data:out></p:row>"
        "</p:InlineTable></p:MapValues></p:DerivedField></p:LocalTransformations>");
    try {
      const cpmml::Model model = cpmml::Model::from_buffer(mapped);
      CHECK(model.evaluate(cpmml::Input{{"s", "a"}}).as_double() == 7.0);
      CHECK(model.evaluate(cpmml::Input{{"s", "b"}}).as_double() == 3.0);
    } catch (const std::exception& e) {
      std::cerr << "FAIL InlineTable columns: " << e.what() << "\n";
      ++failures;
    }
  }
  // Line numbers are the document's: a multi-line foreign element removed
  // before an error leaves the error's line where it was.
  {
    const std::string bad = replace_once(with_prefix, "</p:MiningSchema>",
                                         "</p:MiningSchema><p:LocalTransformations><p:DerivedField name=\"d\" "
                                         "optype=\"continuous\" dataType=\"double\"><p:FieldRef field=\"nowhere\"/>"
                                         "</p:DerivedField></p:LocalTransformations>");
    const std::string removed = replace_once(bad, "<p:Header/>", "<x:Header xmlns:x=\"urn:example:x\">\n\n</x:Header>");
    const std::string kept = replace_once(bad, "<p:Header/>", "<p:Header>\n\n</p:Header>");
    const std::string error_removed = parsing_error([&] { cpmml::Model::from_buffer(removed); });
    const std::string error_kept = parsing_error([&] { cpmml::Model::from_buffer(kept); });
    CHECK(!error_kept.empty() && error_removed == error_kept);
    CHECK(error_kept.find("line 14:") != std::string::npos);
  }
  // A removed foreign element leaves its parent's text as it was read before
  // P6.49, when it was an element child and the XML reader dropped every
  // blank-only piece beside it: " <x:a/> " stays "" (not the lone blanks "  "
  // a Constant keeps), " <x:a/>b" stays "b", "1<x:a/>2" stays "12". JPMML 1.7.7
  // keeps only the text after the last element child (" ", "b", "2"; D98).
  {
    const auto field = [](const std::string& name, const std::string& content) {
      return "<OutputField name=\"" + name +
             "\" optype=\"categorical\" dataType=\"string\" feature=\"transformedValue\"><Apply "
             "function=\"concat\"><Constant dataType=\"string\">[</Constant><Constant dataType=\"string\">" +
             content + "</Constant><Constant dataType=\"string\">]</Constant></Apply></OutputField>";
    };
    for (const bool prefixed : {false, true}) {
      const std::string doc = replace_once(
          replace_once(prefixed ? with_prefix : xml, prefixed ? "</p:MiningSchema>" : "</MiningSchema>",
                       std::string(prefixed ? "</p:MiningSchema><p:Output>" : "</MiningSchema><Output>") +
                           field("o1", " <x:a/> ") + field("o2", " <x:a>\n</x:a>\n ") + field("o3", " <x:a/>b") +
                           field("o4", "1<x:a/>2") + field("o5", " <!-- c --> <x:a/> ") + field("o6", "a <x:a/> b") +
                           (prefixed ? "</p:Output>" : "</Output>")),
          prefixed ? "<p:PMML " : "<PMML ",
          prefixed ? "<p:PMML xmlns:x=\"urn:example:x\" " : "<PMML xmlns:x=\"urn:example:x\" ");
      try {
        const cpmml::Model model = cpmml::Model::from_buffer(doc);
        const auto out = model.evaluate(cpmml::Input{{"x", "1"}}).str_outputs();
        CHECK(out.at("o1") == "[]");
        CHECK(out.at("o2") == "[]");
        CHECK(out.at("o3") == "[b]");
        CHECK(out.at("o4") == "[12]");
        CHECK(out.at("o5") == "[]");
        CHECK(out.at("o6") == "[a  b]");
      } catch (const std::exception& e) {
        std::cerr << "FAIL blanks beside a foreign element" << (prefixed ? " (prefixed)" : "") << ": " << e.what()
                  << "\n";
        ++failures;
      }
    }
  }
  // A document in UTF-16 is not scanned: a prefixed root is refused with a
  // message that says why; an unprefixed one loads as before.
  const auto utf16le = [](const std::string& ascii) {
    std::string out = "\xFF\xFE";
    for (const char c : ascii) {
      out += c;
      out += '\0';
    }
    return out;
  };
  loads_as_memory_pmml(utf16le(replace_once(xml, "encoding=\"UTF-8\"", "encoding=\"UTF-16\"")), "UTF-16");
  CHECK(parsing_error([&] {
          cpmml::Model::from_buffer(utf16le(replace_once(with_prefix, "encoding=\"UTF-8\"", "encoding=\"UTF-16\"")));
        }) ==
        "not a PMML document: the root element is <p:PMML>; a namespace prefix is read only in a document "
        "in UTF-8 or another ASCII-compatible encoding");
}

int main() {
  default_result_is_answerable();
  default_model_throws();
  mkstring_handles_empty();
  cyclic_derived_fields_are_rejected();
  unsupported_baseline_statistics_are_rejected();
  mean_cluster_distances_is_validated();
  csvreader_reads_past_a_long_row();
  unrecognised_enum_tokens_are_rejected();
  scoring_failures_are_evaluation_errors();
  anomaly_outer_mining_field_defaults_to_return_invalid();
  association_basket_applies_the_mining_schema();
  try {
    loading_from_memory_and_streams();
  } catch (const std::exception& e) {  // a load that should have scored
    std::cerr << "FAIL loading_from_memory_and_streams: " << e.what() << "\n";
    ++failures;
  }

  try {
    namespace_prefixed_documents();
  } catch (const std::exception& e) {
    std::cerr << "FAIL namespace_prefixed_documents: " << e.what() << "\n";
    ++failures;
  }

  try {
    results_of_several_targets();
  } catch (const std::exception& e) {
    std::cerr << "FAIL results_of_several_targets: " << e.what() << "\n";
    ++failures;
  }

  try {
    neural_network_target_results();
  } catch (const std::exception& e) {
    std::cerr << "FAIL neural_network_target_results: " << e.what() << "\n";
    ++failures;
  }

  try {
    mining_model_target_results();
  } catch (const std::exception& e) {
    std::cerr << "FAIL mining_model_target_results: " << e.what() << "\n";
    ++failures;
  }
  try {
    segment_target_optype();
  } catch (const std::exception& e) {
    std::cerr << "FAIL segment_target_optype: " << e.what() << "\n";
    ++failures;
  }
  try {
    mining_model_own_targets();
  } catch (const std::exception& e) {
    std::cerr << "FAIL mining_model_own_targets: " << e.what() << "\n";
    ++failures;
  }

  if (failures > 0) {
    std::cerr << failures << " assertion(s) failed\n";
    return 1;
  }
  std::cout << "api_guards: all checks passed\n";
  return 0;
}
