![cPMML](./docsrc/img/logo.png)

![GitHub](https://img.shields.io/github/license/AmadeusITGroup/cPMML?style=flat-square)
![](https://img.shields.io/badge/STD-C%2B%2B20-blue?style=flat-square)

# High-Performance PMML Scoring

*cPMML* is a C++ library for scoring and forecasting machine learning models serialized with the Predictive Model Markup Language ([PMML 4.4](http://dmg.org/pmml/v4-4/GeneralStructure.html)).
It exposes a minimalist and user-friendly API targeting high performance, with a predictable and minimal memory footprint.

## Supported Models

### Scoring models (`model.predict` / `model.score`)

| PMML Element | Description |
|---|---|
| `TreeModel` | Decision trees |
| `MiningModel` | Ensembles (random forests, gradient boosting, model chains, selectAll) |
| `RegressionModel` | Linear and logistic regression |
| `GeneralRegressionModel` | GLMs (linear, multinomial logistic, ordinal multinomial, Poisson, gamma, tweedie) |
| `NeuralNetwork` | Feed-forward neural networks |
| `SupportVectorMachineModel` | SVM classification and regression (SupportVectors and Coefficients representations) |
| `NearestNeighborModel` | k-NN classification, regression, and clustering (8 distance/similarity metrics, per-field compare functions, weighted voting, derived-field KNNInputs, instanceIdVariable) |
| `NaiveBayesModel` | Naive Bayes |
| `ClusteringModel` | k-means clustering |
| `RuleSetModel` | Rule sets (simple and compound rules) |
| `Scorecard` | Scorecards (attribute and characteristic reason codes) |
| `AssociationModel` | All three algorithms (recommendation, exclusiveRecommendation, ruleAssociation); categorical and transactional schemas; multi-valued output features (ruleId, antecedent, consequent, support, confidence, lift) |
| `BaselineModel` | Baseline / majority class |
| `AnomalyDetectionModel` | Isolation forest anomaly detection |
| `GaussianProcessModel` | Gaussian process regression |
| `TextModel` | Text classification (TF-IDF with TextIndex) |

### Time series models (`model.forecast`)

| `bestFit` value | Algorithm | Notes |
|---|---|---|
| `ExponentialSmoothing` | ETS | All 15 trend × seasonal combinations (additive, multiplicative, damped); seasonal period configurable |
| `StateSpaceModel` | SSM | Explicit F/G/x matrices; intercept offset; PsiVector for exact h-step variance |
| `ARIMA` `conditionalLeastSquares` | ARIMA CLS | Nonseasonal + seasonal (SARIMA); MA residuals; outlier effects |
| `ARIMA` `exactLeastSquares` | ARIMA Kalman | Companion state-space; Kronecker–Lyapunov P₀; FinalStateVector shortcut |
| `GARCH` | GARCH | ARMAPart (ARMA conditional mean) + GARCHPart (ARCH/GARCH conditional variance) |

**Extra TimeSeriesModel features:**
- `transformation="logarithmic|squareroot"` — applied to training data and inverted on output
- `OutlierEffect` — additive, levelShift, transientChange corrections
- `SeasonalComponent` — SARIMA polynomial convolution φ(B)·Φ(B^m)
- `DynamicRegressor` — transfer function N(B)/D(B); `futureValuesMethod="constant"` or `"userSupplied"`
- `forecast_with_variance(h)` — h-step prediction intervals for all algorithms

### PMML features

| Feature | Details |
|---|---|
| `MiningSchema` | Active, target, supplementary, group fields; missing/invalid/outlier value handling |
| `TransformationDictionary` / `LocalTransformations` | DerivedField, NormContinuous, NormDiscrete, Discretize, MapValues, FieldRef, Constant, Apply |
| `Output` | predictedValue, predictedDisplayValue, probability, entityId, residual, transformedValue |
| `Targets` | Rescaling, casting, prior corrections |
| `Built-in functions` | Arithmetic, boolean, string (uppercase, lowercase, substring, trimBlanks, concat, replace, matches), value functions (isMissing, isNotMissing, isIn, isNotIn, if) |
| `TextIndex` | TF-IDF term frequency with tokenization and normalization |

## API

### Scoring

```cpp
#include "cPMML.h"

cpmml::Model model("IrisTree.xml");
std::unordered_map<std::string, std::string> sample = {
    {"sepal_length", "6.6"},
    {"sepal_width",  "2.9"},
    {"petal_length", "4.6"},
    {"petal_width",  "1.3"}
};

// Fast raw prediction
std::cout << model.predict(sample);  // "Iris-versicolor"

// Full prediction with probabilities and output fields
cpmml::Prediction pred = model.score(sample);
std::cout << pred.as_string();       // "Iris-versicolor"
for (auto& [cls, prob] : pred.distribution())
    std::cout << cls << ": " << prob << "\n";

// Named output fields (probability, confidence, entityId, etc.)
for (auto& [name, val] : pred.num_outputs())
    std::cout << name << ": " << val << "\n";
for (auto& [name, val] : pred.str_outputs())
    std::cout << name << ": " << val << "\n";
```

### Association model (transactional basket scoring)

```cpp
#include "cPMML.h"

cpmml::Model model("ShoppingRules.zip", true);

// Transactional models accept collection-valued inputs via FieldValue variant
using cpmml::FieldValue;
std::unordered_map<std::string, FieldValue> basket = {
    {"item", std::vector<std::string>{"bread", "butter", "milk"}}
};

cpmml::Prediction pred = model.score(basket);
for (auto& [name, val] : pred.str_outputs())
    std::cout << name << ": " << val << "\n";
// "Recommendation: [1, 3, 5]"
```

### Time series forecasting

```cpp
#include "cPMML.h"

cpmml::Model model("AirPassengers_ETS.zip", true);

// Point forecasts
std::vector<double> forecast = model.forecast(12);

// Point forecasts + variance
std::vector<std::pair<double, double>> fv = model.forecast_with_variance(12);
for (auto [point, var] : fv)
    std::cout << point << " ± " << std::sqrt(var) << "\n";

// With user-supplied regressor values
std::unordered_map<std::string, std::vector<double>> regressors = {
    {"gdp", {1.02, 1.03, 1.04}}
};
std::vector<double> forecast_reg = model.forecast(3, regressors);
```

### Loading from memory or a stream

A model can be loaded from bytes already in memory, or from any
`std::istream`, as well as from a file path. The bytes are either a zip
archive (recognised by its `PK\x03\x04` signature; its first entry is the
PMML document, as for `Model(path, true)`) or the PMML document's XML text.
Once read, the document loads exactly as it does from a file: same results,
same warnings, same `cpmml::ParsingException` messages.

```cpp
#include <fstream>
#include "cPMML.h"

// bytes from a database, a network response, an embedded resource...
std::vector<char> bytes = fetch_model_bytes();
cpmml::Model model = cpmml::Model::from_buffer(bytes.data(), bytes.size());
bytes.clear();  // the model does not refer to the buffer after the call

std::string xml = R"(<PMML version="4.4" ...>...</PMML>)";
cpmml::Model from_text = cpmml::Model::from_buffer(xml);  // std::string_view

std::ifstream in("IrisTree.zip", std::ios::binary);  // binary for an archive
cpmml::Model from_stream = cpmml::Model::from_stream(in);
```

An empty buffer or stream, a stream already in a failed state, a truncated
archive, text that is not XML and XML whose root element is not `PMML`
throw `cpmml::ParsingException`. A stream is read through its buffer,
so its exceptions mask never fires and its state bits are left as they were.

### Models with several targets

A model's targets are its MiningFields of usageType `target` (or
`predicted`), in the order its MiningSchema declares them. The first is the
model's target: `as_string()`, `as_double()`, `distribution()` and `empty()`
of the Result `evaluate()` returns are its prediction, as they always were.

```cpp
cpmml::Model model("TwoTargets.zip", true);
std::vector<std::string> names = model.target_names();  // {"y1", "y2"}

cpmml::Result result = model.evaluate(sample);
for (const std::string& name : result.targets()) {     // the same list
  cpmml::Result of_target = result.target(name);       // y1: result itself
  if (!of_target.empty()) std::cout << name << " = " << of_target.as_string() << "\n";
}
result.target("x");  // throws std::out_of_range: not a target of the model
```

`target(name)` of another target holds that target's prediction and
distribution, or is empty when the model does not predict it: in this
release a NeuralNetwork predicts every target, each from the NeuralOutputs
that decode it and after its own Target; a MiningModel under `selectFirst`,
`selectAll` or `modelChain` predicts each of its targets from the segments
that predict it (below); every other model type predicts its first target
only. A model without a
target MiningField (clustering, association) has no targets: `targets()` is
empty and `target()` throws. Every OutputField value is in the Result
`evaluate()` returns, whichever target it reads: an OutputField reads the
prediction of the target its `targetField` names, and without `targetField`
the model's target's. Every feature but `transformedValue` and `decision`
reads that target's prediction (`predictedValue`, `probability`, `residual`
and the like, but also `entityId`, `clusterId`, `ruleValue`, `reasonCode`),
so all of them have no value when `targetField` names a target the model
does not predict. In a model
with several target MiningFields such an OutputField gets a load warning
(Output.html: "targetField is a required attribute in case the model has
multiple target fields"). `output_name()` names an OutputField of the
model's target only.

A MiningModel's targets are its own target MiningFields. A segment predicts
the MiningModel's target its own first target MiningField names (a
NeuralNetwork or MiningModel segment each of its targets the same way); a
segment without a target MiningField, or whose target the MiningModel does
not list as a target, predicts the MiningModel's target, as before. Under
`selectFirst` the selected segment's predictions are those of the targets it
predicts, and every other target has none for that record; under
`modelChain` the last segment executed decides the same way (an earlier
step's prediction reaches the later steps through its OutputFields only);
under `selectAll` each target's prediction is the collection of the
predictions of the selected segments that predict it, `[]` when none does.
The MiningModel's own Target of a target (the model's target or another)
applies to that target's prediction: `min`, `max`, `rescaleFactor`,
`rescaleConstant`, `castInteger` and a TargetValue `displayValue` to a
segment's prediction of it, and its priors (`TargetValue@priorProbability`)
or `TargetValue@defaultValue`, when it has them, to a record in which no
segment predicts it: the deciding segment predicts another target, no
segment is selected, or under `selectAll` no selected segment predicts it.
Under `selectAll` the prior is then the target's value (`b`, `7.0`), not a
collection of one entry, and without priors or `defaultValue` the
prediction stays `[]`; a collection with entries is not transformed (the
binder warns, W-TARGET-COLLECTION). A Target of another target that the
engine cannot build (an attribute that is not of its XSD type, two
TargetValues of one class) is a load error, as such a Target of the model's
target is; a Target naming a field the model does not predict is not
applied, with the load warning W-TARGET-IGNORED.
The other methods (`sum`, `average`, `majorityVote`, ...) combine every
segment's prediction as the MiningModel's target, as before; a document
whose segments' target MiningFields name different fields there does not
load (E-SEGMENT-TARGETS-DIFFER; MultipleModels.html: "For the first seven
combination methods the models in all segments must have the same target
variable").

## Set-up

#### Linux / Mac
```
git clone https://github.com/AmadeusITGroup/cPMML.git && cd cPMML && ./install.sh
```
##### Prerequisites
- Git
- CMake >= 3.5.1
- Compiler with C++20 support (GCC 10+, Clang 12+, MSVC 2019+)
- Eigen3 (header-only, included via `CPM`)

#### Windows
```
git clone https://github.com/AmadeusITGroup/cPMML.git && cd cPMML && install.bat
```
##### Prerequisites
- Git
- CMake >= 3.5.1
- MinGW-W64 with C++20 support

## Changelog

### Changed: these documents no longer load (a classification MiningModel with `median`)

A MiningModel with `functionName="classification"` whose Segmentation has
`multipleModelMethod="median"` no longer loads (E-CLASSIFICATION-MEDIAN,
`MiningModel "m": multipleModelMethod="median" under
functionName="classification" is not implemented ...`). MultipleModels.html
applies median "to the predicted probabilities of target categories in each
of the models used for the case, then the winning category is selected based
on the highest combined probability"; the previous release read the
segments' predicted classes as numbers instead and returned their median
with no probabilities, so an integer target predicted a median class that
need not be the spec's, and a string target failed every record (`"a" is
not a number`). A nested MiningModel is refused by its own Segmentation.
Regression's `median` (of the predicted values) and the other
classification methods are unchanged. The binder's report gives the same
message.

### Changed: a NearestNeighborModel over DerivedFields reads its training cells as the document's text

A NearestNeighborModel whose KNNInputs are DerivedFields now reads each
training cell as it reads one of a model whose KNNInputs are the fields
themselves: as the document's text, through the field's MiningField. An
integer field's cell `2.0` or `2e0` is the integer 2, where the previous
release refused the document (`Invalid value for field x: "2.0" is not a
valid integer`); a cell `-1.0` is the missing value `-1` the DataDictionary
declares and takes its `missingValueReplacement`. A training cell outside
its field's Values or Intervals under an explicit
`invalidValueTreatment="returnInvalid"` now makes every record an invalid
result, as the default does, where the previous release refused the
document; in a column that no KNNInput reads, through no DerivedField, it
leaves the records scored. A cell that is no value of its type (`abc` on a
double field) under returnInvalid or asIs is still a load error, now with
the message `"abc" is not a valid double`. One kind of document that loaded
before scores differently: an integer field's cell with a decimal point or
an exponent under `invalidValueTreatment="asMissing"` or `"asValue"`, which
the previous release replaced (by `missingValueReplacement` or
`invalidValueReplacement`) and which is now read as written, as when the
KNNInput is the field itself: `2.0` is 2 (as JPMML 1.7.7 reads it), `2.5`
is the number 2.5 (JPMML 1.7.7 finds it invalid and replaces it).

### Changed: these documents no longer load (an `if` that mixes a boolean with a string or a number)

An `if` whose THEN and ELSE are a boolean and a string or a number no longer
loads (E-TYPE-BOOLEAN-MIXED, `Apply "if" in RegressionModel: THEN is string
and ELSE is boolean: no common type ...`) unless its value is taken as a
string: Functions.html says boolean dataTypes "can not be mixed with other
types in a defined function without explicitly defining the expected output
dataType". The previous release cast the mix as a number, so an OutputField
without dataType over `if(b, s, bb)` wrote `-1.0` for the string and `1.0` /
`0.0` for the boolean, and a number field read `true` as `1.0`. The refused
positions are an OutputField without dataType, a number or boolean
DerivedField or OutputField, an argument of arithmetic, of a comparison, of
`not`, `and`, `or`, the condition of an `if`, and the branch of an outer
`if` that is not taken as a string. Where the value is taken as a string (a
string DerivedField or OutputField, `concat`, a string parameter such as
`uppercase` or `stringLength`) the `if` is a string, as before, its boolean
branch written `true` / `false`. The binder's report gives the same message.

### Changed: NeuralNetwork outputs invert descending normalizations; a normalization without an inverse no longer loads

A NeuralOutput whose `NormContinuous` (its own, or that of a DerivedField the
output reads its target through) has `LinearNorm` norm values that descend is
now denormalized by the inverse of that normalization: the prediction is the
`orig` of the segment whose norm interval holds the neuron's activation,
interpolated, and extrapolated from the nearest segment outside the norm
range. The previous release walked every normalization as if its norm values
ascended, so with three or more descending points it took the wrong segment
(over (0, 2), (20, 1), (30, 0) an activation of 1.5 gave 15 instead of 10).
Normalizations with two points, or with ascending norm values, score exactly
as before.

A NeuralNetwork whose output is denormalized by a `NormContinuous` whose norm
values rise and fall (or one of which is NaN) no longer loads
(E-NEURAL-NORM-NOT-MONOTONE): two of its segments map onto one activation, so
the inverse the specification asks for is not a function.

### Changed: NeuralNetwork outputs read their target through aliases and invert every normalization; linear neurons read their own connections only

A NeuralOutput whose `NormContinuous` or `NormDiscrete` names a DerivedField
that is an alias of the target (`<FieldRef field="y"/>`, or a chain of such
aliases) now predicts that target, as a `FieldRef` output through the same
alias already did; the previous release left it out, so the target could get
no prediction. A `NormDiscrete` of an alias of the target is a class of the
target, so beside the target's own output of the same value it names that
class twice and the document no longer loads (E-KEY-DUPLICATE).

An output that reaches its target through a DerivedField whose expression is
a `NormContinuous` of the target (`<FieldRef field="d"/>`, d a NormContinuous
of y) is now denormalized by that NormContinuous's inverse (NeuralNetwork.html:
"the scoring procedure must apply the inverse of the normalization"); before,
the neuron's activation was the prediction. When the chain holds several
normalizations (the output's own NormContinuous of such a d, for instance)
their inverses are applied one after the other, the output's own first.

A Neuron with a linear sum (any activation function but radialBasis) that has
no `Con` from some neuron of the previous layer now sums over its own Cons
only. Before, it read that neuron with the weight 0, so an infinite activation
there (an input of 1e308 times a weight of 10, or `INF`) made the network
predict NaN. Networks whose neurons have a finite input, or a Con from every
neuron of the previous layer, score exactly as before.

### Changed: a NeuralNetwork output of a field that is not a target is left out; radialBasis neurons read their own connections only

A NeuralOutput whose `NormContinuous`, `FieldRef` or `NormDiscrete` names a
field that is not a target of the model (an input, for instance, or a
DerivedField that reads one) is now left out of every target's prediction,
with the load warning W-NEURAL-OUTPUT-UNUSED, in a regression network as in a
classification one. Before, it was read as an output of the model's target:
in a regression network the first such output could be the prediction, and in
a classification network a `NormContinuous` or `FieldRef` output became a
class named after the target. An output that is a `FieldRef` of a
DerivedField is read as that DerivedField, so a DerivedField that refers to
the target still predicts it. When every output of a target is left out, that
target has no prediction from the network (its Target's priors or
defaultValue apply when given). A network without a target MiningField reads
every output as its target's, as before.

A radialBasis Neuron that has no `Con` from some unit of the previous layer
now takes its distance over its own Cons only (NeuralNetwork.html: the
centre's coordinates "stored in Con elements"). Before, it read each unit it
had no Con from at the coordinate 0. Networks whose radialBasis neurons read
every unit of the previous layer score exactly as before.

### Changed: NeuralNetwork connections and outputs are read from every layer; malformed networks no longer load

A NeuralNetwork `Con` may come from a `NeuralInput` or a `Neuron` of any
earlier layer, and its weight now counts (NeuralNetwork.html: "The neuron
identified by from may be part of any layer"); such a Con was dropped
silently unless it came from the previous layer. A `NeuralOutput` whose
`outputNeuron` is a neuron of a hidden layer now reads that neuron's
activation; it read 0.0. Scores of such networks change to the spec's (and
JPMML's) values. In a classification network, a NeuralOutput whose
`NormDiscrete` names a field that is not a target of the model (an input,
for instance) is no longer read as a class of the target, where its value
could replace the target's own class of the same name; it is left out, with
the load warning W-NEURAL-OUTPUT-UNUSED (its neuron still takes part in its
layer's softmax or simplemax).

These documents no longer load: a Con `from`, or an `outputNeuron`, that
names no NeuralInput or Neuron (E-NEURON-REF-UNKNOWN); a Con from a neuron of
its own layer or of a later layer, a recurrent connection the spec gives no
evaluation order for (E-NEURON-REF-INVALID); an `outputNeuron` naming a
NeuralInput ("an output neuron is defined by a Neuron", E-NEURON-REF-INVALID);
two Cons of one Neuron from one node, which kept only the later weight, and
one id given to two nodes (NeuralInputs and Neurons), which could crash the
load (E-KEY-DUPLICATE). The binder's report gives the same messages.

### Changed: these documents no longer load (an ordinal field's Values list one value twice)

An ordinal field whose valid Values list one value twice no longer loads
(E-KEY-DUPLICATE, `DataField "o": Values 1 and 3 name value "b" twice in its
ordinal order, which keeps the first place and would lose the later one
...`). DataDictionary.html: "For ordinal fields, if a sequence of Value
elements is given, the sequence defines the ascending order on the
respective field"; such a document loaded and the order silently kept the
first place and dropped the later one (`b`, `a`, `b` ordered b < a). One
value is one value of the field's type, as for the entry below (`2` and
`2.0`, `0` and `-0`, any two `NaN`, `true` and `1`; a string as written, so
`b ` twice but not `b` beside `b `). A DataField of optype ordinal is
refused at its declaration; a DataField that a MiningField reads as ordinal
(`optype="ordinal"` on the MiningField), and an ordinal DerivedField or
OutputField with Values, are refused when an ordering (`lessThan`,
`greaterThan`, ... as a SimplePredicate or an Apply) builds their order. An
invalid or missing Value listed twice, and a repeat in a categorical or
continuous field's Values, load as before. The binder's report gives the
same message at the later Value.

### Changed: these documents no longer load (a DataField value listed under two properties)

A DataField whose Values list one value twice with different properties
(`valid` and `invalid`, `valid` and `missing`, or `invalid` and `missing`)
no longer loads (E-KEY-DUPLICATE, `DataField "x": Values 1 and 3 name value
"a" twice, as valid and as invalid ...`). DataDictionary.html gives a value
one of three properties ("Valid value: A value which is neither missing nor
invalid"); such a document loaded and the later Value silently changed what
the earlier one declared (the input was then invalid, or missing). One value
is one value of the field's type: `1` and `1.0` of a double or integer
field, `0` and `-0`, any two `NaN`, `true` and `1` of a boolean, two texts
of a float field that read as one float; a string field's Values are one
value when written alike (`a ` twice, but not `a` beside `a `). A value
listed twice under the same property loads as before. The binder's report
gives the same message at the later Value.

### Changed: these documents no longer load (one category text with trailing blanks written twice)

A category text written with trailing blanks (which DataDictionary.html
forbids: "categorical values in PMML must not have trailing blanks") is read
without them where the input it is compared with is a categorical string.
When one table writes such a text twice identically, both are now read the
same way, so the table meets the text twice as it would without the blanks:

- a MapValues whose InlineTable has two rows with one key cell written
  `<in>a </in>` (and the other cells one value) no longer loads
  (E-KEY-DUPLICATE, "MapValues: InlineTable rows 1 and 2 name key <in>a
  </in> twice ..."): it loaded and the second row could match no input;
- a RegressionTable with two CategoricalPredictors of one field whose value
  is written `a ` twice, and a BayesInput with two PairCounts whose value is
  written `p ` twice, no longer load (E-KEY-DUPLICATE): they loaded and the
  second entry was never used;
- a DataField whose Values list `a ` twice with different properties
  (`valid` and `invalid`, or `valid` and `missing`) treats the input `a` as
  the same document written without the blanks does (invalid, or missing);
  the second Value used to match no input (since the entry above, such a
  DataField no longer loads).

Two texts that differ (`a` beside `a `, `a ` beside `a<tab>`) are read as
before. The E-KEY-NAN load error (a NaN MapValues key or SimpleSetPredicate
Array member) names the row and its cell as written, or the member's
position and text, in the same words as the binder's report.

### Changed: a segment's ordinal target; a second target's Target that cannot be built

- A classification RegressionModel inside a Segment reads whether its
  target is ordinal from its own target MiningField's `optype`, else from
  the DataField, as it scores it; the enclosing MiningModel's MiningField
  `optype` no longer applies there. A segment with `normalizationMethod`
  `logit`, `probit`, `cloglog`, `loglog` or `cauchit` and more than two
  RegressionTables over an ordinal DataField whose MiningModel's MiningField
  says `categorical` loads again (it was refused with
  E-NORMALIZATION-LINK-CATEGORICAL), and one over a categorical DataField
  whose MiningModel's MiningField says `ordinal` no longer loads
  (E-NORMALIZATION-LINK-CATEGORICAL; it loaded and scored the ordinal
  formula).
- A MiningModel's own Target of a target after the first whose attribute is
  not of its XSD type (`min="abc"`, `castInteger="bogus"`, a TargetValue
  `defaultValue="abc"`), or that lists one class twice (or two texts that
  read as one class), no longer loads, as such a Target of the model's
  target does not (E-KEY-DUPLICATE for the classes); it loaded with the
  warning W-TARGET-IGNORED and was not applied.

### Changed: a MiningModel's own Target applies to each of its targets

A MiningModel with several target MiningFields applies its own Target of a
second target to that target's prediction, as it does the model's target's
(see "Models with several targets" above): `Result::target(name)` and the
OutputFields of that target are rescaled, clipped, cast and named by its
displayValue, and take its priors or `TargetValue@defaultValue` when no
segment predicts it (they kept the segment's prediction, or had no value).
A `selectAll` MiningModel whose selected segments predict a target with
no entry (no segment selected, or none of them predicts it) gives that
target its Target's priors or `TargetValue@defaultValue` as its value
(`b`, not `[]`; JPMML 1.7.7 alike when no segment is selected), and a
regression `selectAll` MiningModel with a Target no longer fails every
record ("the prediction "[-1.0]" is no number"): its collections are
returned as they are, the Target's transformations not applied to them.

### Changed: these documents no longer load

Four kinds of document the PMML specification forbids loaded (the binder's
report mode gave a warning for each) and now fail to load: the
`cpmml::ParsingException` names the code, the element and the specification
page, and the line for the three the load-time binder finds:

- a MiningModel whose `multipleModelMethod` combines its segments'
  predictions (`majorityVote`, `weightedMajorityVote`, `average`,
  `weightedAverage`, `median`, `weightedMedian`, `max`, `sum`,
  `weightedSum`) and whose segments' target MiningFields name different
  fields (E-SEGMENT-TARGETS-DIFFER, was W-SEGMENT-TARGETS-DIFFER;
  `selectFirst`, `selectAll` and `modelChain` give each target its
  segments' predictions and still load);
- an AssociationModel with two AssociationRules of one `id` (a rule
  without `id` counts as its position among the rules, from 1)
  (E-KEY-DUPLICATE, was W-RULE-ID-TWICE);
- an AssociationModel whose AssociationRule `antecedent` or `consequent`
  names no Itemset, or whose ItemRef names no Item (E-ASSOCIATION-REF-UNKNOWN,
  was W-ASSOCIATION-REF-UNKNOWN; a record that needed such an itemset failed
  with "unordered_map::at: key not found");
- a classification RegressionModel with `normalizationMethod` `logit`,
  `probit`, `cloglog`, `loglog` or `cauchit`, a target that is not ordinal
  and more than two RegressionTables (E-NORMALIZATION-LINK-CATEGORICAL, was
  W-NORMALIZATION-LINK-CATEGORICAL; Regression.html, Valid combinations:
  "classification other any ERROR").

### Changed: a MiningModel predicts each of its targets

A MiningModel with several target MiningFields whose method is
`selectFirst`, `selectAll` or `modelChain` gives each target the predictions
of the segments that predict it (see "Models with several targets" above):
`Result::target(name)` and the OutputFields whose `targetField` names a
second target give that target's prediction (they had no value), and the
model's target (the first) no longer reports a segment's prediction of
another target as its own: for a record whose deciding segment predicts
another target it gets no prediction from the segments, so the MiningModel's
own Target finishes it as a record no segment predicts, with its priors
(`TargetValue@priorProbability`, classification) or its
`TargetValue@defaultValue` (regression) when it has them, otherwise no
prediction (JPMML 1.7.7 gives no value there). A `defaultValue` written on
`Target` itself is not a PMML attribute (pmml-4-4.xsd declares it on
`TargetValue` only) and is ignored. A
residual OutputField of a second target, the MiningModel's or a segment's,
reads that target's actual value through the MiningModel's MiningField, so
an invalid one fails the record under `returnInvalid`. A MiningModel with one
target MiningField, and every aggregating method, score as before; under
an aggregating method, segments whose target MiningFields name different
fields are a load error since the change "these documents no longer load"
above.

### Changed: namespace-prefixed PMML documents load

An element is identified by its namespace and local name, not by its prefix
(Namespaces in XML 1.0), so a document written with prefixes --
`<p:PMML xmlns:p="http://www.dmg.org/PMML-4_4">` with every element
prefixed, a second prefix or a default namespace re-declared on an inner
element, all bound to a PMML namespace (`http://www.dmg.org/PMML-<d>_<d>` or
`https://...`, or the root's) -- loads and scores as its unprefixed copy
does; it was refused ("not a PMML document: the root element is <p:PMML>;
only an unprefixed <PMML> root is supported", or "unsupported model type").
A prefixed element of another namespace, or with an undeclared prefix,
outside an `Extension` (or an InlineTable `row`) is not a PMML element and is
ignored with everything in it (load warning W-ELEMENT-FOREIGN); before, an
Apply or a predicate counted it as one of its arguments and the document did
not load. Unprefixed elements are read as PMML elements whatever their
default namespace, as before (W-NAMESPACE-NOT-PMML when it is not PMML's or
the root has none). A root `<p:PMML>` whose prefix is not declared is
refused ("... whose namespace prefix "p" is not declared"), and so is a
prefixed root in a UTF-16 or UTF-32 document, which cPMML does not scan for
prefixes. A document that loaded before scores as before: a foreign element
was looked past by every reader that finds children by name, and failed the
load where a reader counts children; the text of an element holding one is
the text it had before (the blank-only pieces beside the foreign element are
dropped, so `<Constant> <x:a/> </Constant>` is still the empty string).

### Changed: a NeuralNetwork predicts each of its targets

A NeuralNetwork with several target MiningFields decodes each target from
the NeuralOutputs whose field names it: the model's target (the first) no
longer takes the classes or the outputs of another target, and
`Result::target(name)` and the OutputFields whose `targetField` names another
target give that target's prediction, after its own Target (they had no
value). A residual OutputField of another target reads that target's actual
value through its MiningField, so an invalid one fails the record under
`returnInvalid`; and a second target's prediction is checked against its own
dataType, so an integer regression target predicted as 1.5 now fails the
whole record, as the model's target does (JPMML alike). A target that no
NeuralOutput decodes gets no prediction from the network: its Target's
priors (classification) or defaultValue (regression) apply when stated,
otherwise it has no prediction (load warning W-NEURAL-TARGET-NO-OUTPUT). A
second target whose outputs or Target would fail a load
check the document never met before (two NormDiscrete values that are one
class once read without trailing blanks, for instance) is left unpredicted
with the load warning W-NEURAL-TARGET-UNEXPOSED, so such documents still
load. A NeuralNetwork layer with `normalizationMethod="simplemax"` now
divides by every sum it is defined for, a negative one included, and gives
no prediction over a sum of 0 or one that is not finite.

### Added: the targets of a Result

Public API addition: `Result::targets()`, `Result::target(const std::string&)`
and `Model::target_names()` name a model's target MiningFields and give each
target's result (see "Models with several targets" above); the existing calls
keep meaning the model's target, its first target MiningField. Changed: an
OutputField whose `targetField` names a target other than the model's first
reads that target's prediction, so it has no value where the model does not
predict that target (it reported the first target's values); this holds for
every feature but `transformedValue` and `decision`, `entityId`, `ruleValue`,
`reasonCode` and the like included, and
`Model::output_name()` no longer names such an OutputField.

### Added: loading a model from memory or a stream

Public API addition: `Model::from_buffer(const char* data, std::size_t size)`,
`Model::from_buffer(std::string_view bytes)` and
`Model::from_stream(std::istream& in)` load a model from a zip archive or the
XML text held in memory or read from a stream (see "Loading from memory or a
stream" above). The path constructors are unchanged. A document whose root
element is not `PMML` is now refused, from a file as from memory, with
"not a PMML document: the root element is <name>, not <PMML>" instead of
"unsupported model type" (a prefixed `<p:PMML>` loads since the change
"namespace-prefixed PMML documents load" above).

### Breaking: values are written as Java writes them

Every value cPMML turns into text -- `Result::as_string()`, string
`str_outputs()`, selectAll collections, the class labels of a numeric target --
is now written the way JPMML writes it, which is the way Java writes the
value's type (`src/utils/java_format.h`):

| value | before | now |
|---|---|---|
| double prediction 1.5 | `1.500000` | `1.5` |
| double 2 | `2.000000` | `2.0` |
| double 1e7, 1e-4 | `10000000.000000`, `0.000100` | `1.0E7`, `1.0E-4` |
| double 1e-7 | `0.000000` | `1.0E-7` |
| infinite, NaN | `INF`, `-INF`, `NaN` | `Infinity`, `-Infinity`, `NaN` |
| float target 0.1 | `0.100000` | `0.1` (Float.toString) |
| integer target 7 | `7.000000` | `7` |
| class value="1" of a double target | `1` | `1.0` |
| class value="1" of a boolean target | `1` | `true` |
| selectAll entry without a prediction | `[1.5, ]` | `[1.5, null]` |
| string OutputField over a number | no value | the number's text (`3`, `0.1`, `true`) |

Doubles are the shortest decimal that reads back as the same double (Java's
`Double.toString`), plain between 10^-3 and 10^7 and in scientific notation
outside. Code that parsed `as_string()` with `std::stod` keeps working, except
for `Infinity`; code that compared it with a six-decimal string must change.
`as_double()`, `num_outputs()` and `distribution()` values are unchanged.
`tools/cross-validate-text.py` checks the text against JPMML 1.7.7 over the
whole fixture suite.

## Documentation

Please refer to the [official documentation](https://amadeusitgroup.github.io/cPMML/) for further details.

## Contributing

Please read [CONTRIBUTING.md](CONTRIBUTING.md) for details on how to submit your pull requests.

## Authors

* **Paolo Iannino** - *Initial work* - [Paolo](https://github.com/piannino)
* **Khalid Daoud** - *Time series, SVM, k-NN, association transactional, cross-validation framework*

See also the list of [contributors](https://github.com/AmadeusITGroup/cPMML/contributors) who participated in this project.

## License

This project is licensed under the MIT License - see the [LICENSE.md](LICENSE.md) file for details
