/*******************************************************************************
 * The binder in report mode (src/bind/, docs/design/typed-core.md §3.7,
 * design commit P1.2).
 *
 * Two parts:
 *
 * 1. Rule cases: small documents, each with the multiset of diagnostic codes
 *    the spec rule it cites makes the binder report (expected values come from
 *    the spec and the design's decisions, never from cPMML). A case fails when
 *    the codes differ in any way, so a rule that is broken, or one that fires
 *    where it should not, fails.
 *
 * 2. The baseline: every fixture under test/data/model, every benchmark model
 *    (benchmark/data/model) and every staged fixture (test/data/pending/model)
 *    is bound, and its diagnostics are compared with
 *    test/data/bind_baseline.txt. Within a document, identical diagnostics
 *    (same code and message) are one line with their count; lines are sorted
 *    by document, line, code and message:
 *
 *      <document>:<line> TAB <code> TAB <count> TAB <model> TAB <message>
 *
 *    This is the evidence the strictness decisions of P2 are made with (Q3,
 *    Q4, Q6, Q7, P2.7, K1/D22, B12, B17/B24, B42, D26).
 *
 * Usage: bind_report.exe <source-dir> [--update]
 *   --update  rewrite test/data/bind_baseline.txt from this run
 * Exit 0 when every rule case holds and the baseline matches.
 *******************************************************************************/

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

// miniz.h defines static zlib-compatible wrappers this file does not use.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include <miniz.h>
#pragma GCC diagnostic pop

#include "bind/binder.h"

namespace fs = std::filesystem;
using cpmml::bind::Binder;
using cpmml::bind::Diagnostic;

namespace {

int failures = 0;
int checks = 0;

// ---------------------------------------------------------------- rule cases
std::string pmml(const std::string& dictionary, const std::string& rest) {
  return "<?xml version=\"1.0\"?>\n<PMML xmlns=\"http://www.dmg.org/PMML-4_4\" version=\"4.4\">\n<Header/>\n"
         "<DataDictionary>\n" +
         dictionary + "</DataDictionary>\n" + rest + "</PMML>\n";
}

std::string field(const std::string& name, const std::string& type, const std::string& optype = "continuous",
                  const std::string& content = "") {
  return "<DataField name=\"" + name + "\" optype=\"" + optype + "\" dataType=\"" + type + "\">" + content +
         "</DataField>\n";
}

// A RegressionModel over `fields` (MiningFields), with optional content.
std::string regression(const std::string& mining, const std::string& content = "", const std::string& name = "m") {
  return "<RegressionModel modelName=\"" + name + "\" functionName=\"regression\">\n<MiningSchema>" + mining +
         "</MiningSchema>\n" + content + "<RegressionTable intercept=\"0\"/>\n</RegressionModel>\n";
}

std::string mf(const std::string& name, const std::string& extra = "") {
  return "<MiningField name=\"" + name + "\"" + (extra.empty() ? "" : " " + extra) + "/>";
}

std::string derived(const std::string& name, const std::string& type, const std::string& expr,
                    const std::string& optype = "continuous") {
  return "<DerivedField name=\"" + name + "\" optype=\"" + optype + "\" dataType=\"" + type + "\">" + expr +
         "</DerivedField>\n";
}

std::string lt(const std::string& fields) { return "<LocalTransformations>\n" + fields + "</LocalTransformations>\n"; }
std::string td(const std::string& fields) {
  return "<TransformationDictionary>\n" + fields + "</TransformationDictionary>\n";
}
std::string ref(const std::string& f) { return "<FieldRef field=\"" + f + "\"/>"; }
std::string call(const std::string& fn, const std::string& args, const std::string& extra = "") {
  return "<Apply function=\"" + fn + "\"" + (extra.empty() ? "" : " " + extra) + ">" + args + "</Apply>";
}
std::string constant(const std::string& text, const std::string& type = "") {
  return "<Constant" + (type.empty() ? "" : " dataType=\"" + type + "\"") + ">" + text + "</Constant>";
}

// A TreeModel with one Node holding `predicate`; its target is the string
// field c (kTree).
std::string tree(const std::string& mining, const std::string& predicate, const std::string& extra = "") {
  return "<TreeModel modelName=\"t\" functionName=\"classification\">\n<MiningSchema>" + mining +
         "<MiningField name=\"c\" usageType=\"target\"/>" + "</MiningSchema>\n" + extra +
         "<Node score=\"a\"><True/><Node score=\"a\">" + predicate + "</Node></Node>\n</TreeModel>\n";
}

std::vector<std::string> codes_of(const Binder& b) {
  std::vector<std::string> codes;
  for (const Diagnostic& d : b.diagnostics().all()) codes.emplace_back(d.code);
  std::sort(codes.begin(), codes.end());
  return codes;
}

std::string dump(const Binder& b) {
  std::string s;
  for (const Diagnostic& d : b.diagnostics().all())
    s += "      " + std::to_string(d.line) + " " + std::string(d.code) + " [" + d.model + "] " + d.message + "\n";
  return s;
}

void expect(const std::string& name, const std::string& rule, const std::string& doc,
            std::vector<std::string> expected) {
  ++checks;
  const Binder b(doc);
  std::sort(expected.begin(), expected.end());
  const auto got = codes_of(b);
  if (got == expected) return;
  ++failures;
  std::string want, have;
  for (const auto& c : expected) want += c + " ";
  for (const auto& c : got) have += c + " ";
  std::cerr << "FAILED rule case " << name << "\n    rule: " << rule << "\n    expected: " << want
            << "\n    got:      " << have << "\n"
            << dump(b);
}

void check(bool cond, const std::string& what, const std::string& rule) {
  ++checks;
  if (cond) return;
  ++failures;
  std::cerr << "FAILED " << what << "\n    rule: " << rule << "\n";
}

// The engine's E-KEY-DUPLICATE load error in the report (P6.61): a
// diagnostic of that code at `line` whose message ends with the engine's
// message `text` (after the binder's location prefix). P6.63: `code` names
// another load error the two share (E-KEY-NAN).
void engine_message(const std::string& name, const std::string& doc, std::uint32_t line, const std::string& text,
                    std::string_view code = "E-KEY-DUPLICATE") {
  const Binder b(doc);
  bool found = false;
  for (const Diagnostic& d : b.diagnostics().all()) {
    const std::string message(d.message);
    if (d.code == code && d.line == line && message.size() >= text.size() + 2 &&
        message.compare(message.size() - text.size() - 2, std::string::npos, ": " + text) == 0)
      found = true;
  }
  check(found, "engine message " + name,
        "the engine's message, at line " + std::to_string(line) + ": " + text + "\n" + dump(b));
}

const std::string kNum = field("x", "double") + field("i", "integer") + field("s", "string", "categorical") +
                         field("b", "boolean", "categorical") + field("y", "double") +
                         field("c", "string", "categorical");
const std::string kMining = mf("x") + mf("i") + mf("s") + mf("b") + mf("y", "usageType=\"target\"");
const std::string kTree = mf("x") + mf("i") + mf("s") + mf("b");

void rule_cases() {
  // ---- names and scopes (FieldScope.html)
  expect("td-unresolved", "FieldScope.html: TD fields \"can only reference\" MiningFields and earlier TD fields",
         pmml(kNum, td(derived("d", "double", ref("nope"))) + regression(kMining)), {"E-SCOPE-UNRESOLVED"});
  expect("datafield-duplicate", "DataDictionary.html: \"The name of a DataField must be unique\"",
         pmml(kNum + field("x", "double"), regression(kMining)), {"E-NAME-DUPLICATE"});
  expect("td-duplicates-datafield", "FieldScope.html: DataField names unique from TD DerivedField names",
         pmml(kNum, td(derived("x", "double", ref("y"))) + regression(kMining)), {"E-NAME-DUPLICATE"});
  expect("miningfield-duplicate", "FieldScope.html: \"The names of MiningFields cannot be re-used\"",
         pmml(kNum, regression(kMining + mf("x"))), {"E-NAME-DUPLICATE"});
  // FieldScope.html: LocalTransformations and OutputField names "must be
  // unique from any other names in their scope"; a name equal to a MiningField
  // of the same model is a warning (decided 2026-11-18: AuditTree, IrisTree,
  // IrisMultinomReg), and so is a LocalTransformations DerivedField named like
  // a TD DerivedField (P2.1: fix_derivedfield_shadow loads today).
  expect("local-duplicates-miningfield", "FieldScope.html: LocalTransformations names \"must be unique\" (warning)",
         pmml(kNum, regression(kMining, lt(derived("x", "double", ref("y"))))), {"W-NAME-SHADOWS-MININGFIELD"});
  expect("output-duplicates-miningfield", "FieldScope.html: OutputField names \"must be unique\" (warning)",
         pmml(kNum, regression(kMining,
                               "<Output><OutputField name=\"y\" dataType=\"double\" "
                               "feature=\"predictedValue\"/></Output>")),
         {"W-NAME-SHADOWS-MININGFIELD"});
  expect("local-duplicates-td", "FieldScope.html: LocalTransformations names \"must be unique\" (warning, P2.1)",
         pmml(kNum, td(derived("d", "double", ref("x"))) + regression(kMining, lt(derived("d", "double", ref("y"))))),
         {"W-NAME-SHADOWS-TD"});
  expect("output-duplicates-td", "FieldScope.html: OutputField names \"must be unique\"",
         pmml(kNum,
              td(derived("d", "double", ref("x"))) + regression(kMining,
                                                                "<Output><OutputField name=\"d\" dataType=\"double\" "
                                                                "feature=\"predictedValue\"/></Output>")),
         {"E-NAME-DUPLICATE"});
  expect("local-duplicate", "FieldScope.html: LocalTransformations names \"must be unique\"",
         pmml(kNum, regression(kMining, lt(derived("d", "double", ref("x")) + derived("d", "double", ref("y"))))),
         {"E-NAME-DUPLICATE"});
  expect("output-duplicates-local", "FieldScope.html: OutputField names \"must be unique\"",
         pmml(kNum, regression(kMining,
                               "<Output><OutputField name=\"d\" dataType=\"double\" "
                               "feature=\"predictedValue\"/></Output>" +
                                   lt(derived("d", "double", ref("x"))))),
         {"E-NAME-DUPLICATE"});
  expect("top-level-mining-td", "FieldScope.html: top-level MiningSchema \"can refer only to DataFields\"",
         pmml(kNum, td(derived("d", "double", ref("x"))) + regression(kMining + mf("d"))), {"E-SCOPE-TOP-LEVEL"});
  expect("mining-unknown", "MiningSchema.html: name \"must refer to a field in the scope of the parent\"",
         pmml(kNum, regression(kMining + mf("zz"))), {"E-SCOPE-UNRESOLVED"});
  expect("implicit-datafield", "FieldScope.html: \"all data must flow in through its MiningSchema\" (Q3)",
         pmml(kNum + field("z", "double"), regression(kMining, lt(derived("d", "double", ref("z"))))),
         {"W-SCOPE-IMPLICIT"});
  expect("td-instantiation", "FieldScope.html: instantiated TD fields reference \"MiningFields from the MiningSchema\"",
         pmml(kNum + field("z", "double"),
              td(derived("d", "double", ref("z"))) + regression(kMining, lt(derived("e", "double", ref("d"))))),
         {"W-SCOPE-IMPLICIT"});
  expect("td-not-instantiated", "FieldScope.html: TD fields \"not referenced ... are not instantiated\"",
         pmml(kNum + field("z", "double"), td(derived("d", "double", ref("z"))) + regression(kMining)), {});
  const std::string seg_model = [](const std::string& method, const std::string& seg2_mining) {
    return "<MiningModel functionName=\"regression\"><MiningSchema>" + kMining +
           "</MiningSchema><Segmentation multipleModelMethod=\"" + method + "\"><Segment id=\"1\"><True/>" +
           regression(kMining,
                      "<Output><OutputField name=\"o1\" dataType=\"double\" feature=\"predictedValue\"/></Output>" +
                          lt(derived("loc", "double", ref("x"))),
                      "s1") +
           "</Segment><Segment id=\"2\"><True/>" +
           regression(kMining + seg2_mining, lt(derived("loc", "double", ref("x"))), "s2") +
           "</Segment></Segmentation></MiningModel>\n";
  }("modelChain", mf("o1"));
  expect("chain-output-in-scope",
         "FieldScope.html: \"In a model chain, all Outputs from the segment models become part of the enclosing "
         "mining model scope\"; sibling LocalTransformations names may be duplicated",
         pmml(kNum, seg_model), {});
  expect("select-first-output-not-in-scope", "FieldScope.html: Outputs \"are generally local to a model\"",
         pmml(kNum, "<MiningModel functionName=\"regression\"><MiningSchema>" + kMining +
                        "</MiningSchema><Segmentation multipleModelMethod=\"selectFirst\"><Segment id=\"1\"><True/>" +
                        regression(kMining,
                                   "<Output><OutputField name=\"o1\" dataType=\"double\" feature=\"predictedValue\"/>"
                                   "</Output>",
                                   "s1") +
                        "</Segment><Segment id=\"2\"><True/>" + regression(kMining + mf("o1"), "", "s2") +
                        "</Segment></Segmentation></MiningModel>\n"),
         {"E-SCOPE-UNRESOLVED"});
  // A sub-model MiningField naming an earlier segment's LocalTransformations
  // field: not in the parent's scope, but today's flat name space reads it
  // (fix_ensemble_localtrans_scope), so P2.1 keeps it as a warning.
  expect("chain-sibling-local-flat", "MiningSchema.html: \"must refer to a field in the scope of the parent\" (B14)",
         pmml(kNum, "<MiningModel functionName=\"regression\"><MiningSchema>" + kMining +
                        "</MiningSchema><Segmentation multipleModelMethod=\"modelChain\"><Segment id=\"1\"><True/>" +
                        regression(kMining, lt(derived("d", "double", ref("x"))), "s1") +
                        "</Segment><Segment id=\"2\"><True/>" + regression(kMining + mf("d"), "", "s2") +
                        "</Segment></Segmentation></MiningModel>\n"),
         {"W-SCOPE-FLAT"});
  expect("chain-output-read-by-parent-output", "FieldScope.html modelChain (B15)",
         pmml(kNum, "<MiningModel functionName=\"regression\"><MiningSchema>" + kMining +
                        "</MiningSchema><Output><OutputField name=\"top\" dataType=\"double\" "
                        "feature=\"transformedValue\">" +
                        ref("o1") +
                        "</OutputField></Output><Segmentation multipleModelMethod=\"modelChain\">"
                        "<Segment id=\"1\"><True/>" +
                        regression(kMining,
                                   "<Output><OutputField name=\"o1\" dataType=\"double\" feature=\"predictedValue\"/>"
                                   "</Output>",
                                   "s1") +
                        "</Segment></Segmentation></MiningModel>\n"),
         {});
  expect("chain-output-duplicate", "FieldScope.html: \"Outputs cannot be duplicated across segment\" in a chain",
         pmml(kNum, "<MiningModel functionName=\"regression\"><MiningSchema>" + kMining +
                        "</MiningSchema><Segmentation multipleModelMethod=\"modelChain\"><Segment id=\"1\"><True/>" +
                        regression(kMining,
                                   "<Output><OutputField name=\"o\" dataType=\"double\" feature=\"predictedValue\"/>"
                                   "</Output>",
                                   "s1") +
                        "</Segment><Segment id=\"2\"><True/>" +
                        regression(kMining,
                                   "<Output><OutputField name=\"o\" dataType=\"double\" feature=\"predictedValue\"/>"
                                   "</Output>",
                                   "s2") +
                        "</Segment></Segmentation></MiningModel>\n"),
         {"E-NAME-DUPLICATE"});

  expect("chain-output-duplicates-parent-output",
         "FieldScope.html: segment Outputs \"become part of the enclosing mining model scope\"; OutputField names "
         "\"must be unique from any other names in their scope\"",
         pmml(kNum, "<MiningModel functionName=\"regression\"><MiningSchema>" + kMining +
                        "</MiningSchema><Output><OutputField name=\"o\" dataType=\"double\" "
                        "feature=\"predictedValue\"/></Output><Segmentation multipleModelMethod=\"modelChain\">"
                        "<Segment id=\"1\"><True/>" +
                        regression(kMining,
                                   "<Output><OutputField name=\"o\" dataType=\"double\" feature=\"predictedValue\"/>"
                                   "</Output>",
                                   "s1") +
                        "</Segment></Segmentation></MiningModel>\n"),
         {"E-NAME-DUPLICATE"});
  expect("ensemble-output-same-as-parent-output",
         "FieldScope.html: outside a chain, Outputs \"are generally local to a model\"",
         pmml(kNum, "<MiningModel functionName=\"regression\"><MiningSchema>" + kMining +
                        "</MiningSchema><Output><OutputField name=\"o\" dataType=\"double\" "
                        "feature=\"predictedValue\"/></Output><Segmentation multipleModelMethod=\"sum\">"
                        "<Segment id=\"1\"><True/>" +
                        regression(kMining,
                                   "<Output><OutputField name=\"o\" dataType=\"double\" feature=\"predictedValue\"/>"
                                   "</Output>",
                                   "s1") +
                        "</Segment></Segmentation></MiningModel>\n"),
         {});
  expect("output-named-like-unlisted-datafield",
         "FieldScope.html: DataField names unique only from DataFields and TD DerivedFields; \"In general, field "
         "names in PMML should be unique\"",
         pmml(kNum + field("z", "double"),
              regression(kMining, "<Output><OutputField name=\"z\" dataType=\"double\" "
                                  "feature=\"predictedValue\"/></Output>")),
         {"W-NAME-SHADOWS-DATAFIELD"});
  expect("local-named-like-unlisted-datafield",
         "FieldScope.html: the LocalTransformations-vs-DataFields rule is quoted as PMML 3.0 history",
         pmml(kNum + field("z", "double"), regression(kMining, lt(derived("z", "double", ref("x"))))),
         {"W-NAME-SHADOWS-DATAFIELD"});

  // ---- order (§3.5)
  expect("forward-local",
         "FieldScope.html: \"Forward referencing of fields is not allowed\" (Q4); B12: the later "
         "field's type is known (\"abc\" is not an integer)",
         pmml(kNum, regression(kMining, lt(derived("a", "double", "<NormDiscrete field=\"b2\" value=\"abc\"/>") +
                                           derived("b2", "integer", ref("i"))))),
         {"W-FORWARD-REF", "E-VALUE-MALFORMED"});
  expect("forward-td", "FieldScope.html: TD fields reference \"DerivedFields which appear earlier\"",
         pmml(kNum, td(derived("a", "double", ref("b2")) + derived("b2", "double", ref("x"))) +
                        regression(kMining, lt(derived("cc", "double", ref("a"))))),
         {"W-FORWARD-REF"});
  expect("cycle", "FieldScope.html: \"circular references ... are not valid PMML\"",
         pmml(kNum, regression(kMining, lt(derived("a", "double", ref("b2")) + derived("b2", "double", ref("a"))))),
         {"W-FORWARD-REF", "E-CYCLE"});
  expect("output-transformed-reads-local", "FieldScope.html: the one exception (transformedValue -> LT)",
         pmml(kNum, regression(kMining,
                               "<Output><OutputField name=\"o\" dataType=\"double\" "
                               "feature=\"transformedValue\">" +
                                   ref("d") + "</OutputField></Output>" + lt(derived("d", "double", ref("x"))))),
         {});
  expect("output-forward", "FieldScope.html: other OutputFields \"defined before it\" (D12)",
         pmml(kNum, regression(kMining,
                               "<Output><OutputField name=\"o\" dataType=\"double\" "
                               "feature=\"transformedValue\">" +
                                   ref("p") +
                                   "</OutputField><OutputField name=\"p\" dataType=\"double\" "
                                   "feature=\"predictedValue\"/></Output>")),
         {"W-FORWARD-REF"});
  expect(
      "output-decision-reads-local", "FieldScope.html: the exception names transformedValue only",
      pmml(kNum, regression(kMining, "<Output><OutputField name=\"o\" dataType=\"double\" feature=\"decision\">" +
                                         ref("d") + "</OutputField></Output>" + lt(derived("d", "double", ref("x"))))),
      {"W-FORWARD-REF"});

  // ---- Constant (Transformations.html)
  const auto in_model = [](const std::string& lts) { return pmml(kNum, regression(kMining, lt(lts))); };
  expect("constant-untyped-string", "B8: \"anything else string\"",
         in_model(derived("u", "string", call("uppercase", constant("abc")), "categorical")), {});
  expect("constant-1e10-double", "\"A scientific notation expression like 3.14e+5 ... treated as a double\" (B9)",
         in_model(derived("u", "double", call("+", constant("1e10") + ref("x")))), {});
  expect("constant-nan-string",
         "D10: untyped NaN \"the literal strings will be signified\"; §2.5 no arithmetic on string",
         in_model(derived("u", "double", call("+", constant("NaN") + ref("x")))), {"E-TYPE-PARAM"});
  expect("constant-inf-case", "\"These three constants are case insensitive\" (dataType double)",
         in_model(derived("u", "double", call("+", constant("inf", "double") + ref("x")))), {});
  expect("constant-plus-inf", "D30: XSD 1.1 \"the literals 'INF', '+INF', '-INF', and 'NaN'\", any case in a Constant",
         in_model(derived("u", "double", call("+", constant("+inf", "double") + ref("x")))), {});
  expect("constant-plus-inf-untyped-string", "D10, D30: an untyped +INF is a string; §2.5 no arithmetic on string",
         in_model(derived("u", "double", call("+", constant("+INF") + ref("x")))), {"E-TYPE-PARAM"});
  expect("constant-1e400-double", "D31: scientific notation is a double, beyond the range it rounds to INF",
         in_model(derived("u", "double", call("+", constant("1E400") + ref("x")))), {});
  expect("attribute-plus-inf", "D30: an xs:double (NUMBER) attribute reads +INF (XSD 1.1), case-sensitive",
         pmml(field("x", "double", "continuous",
                    "<Interval closure=\"closedOpen\" leftMargin=\"0\" rightMargin=\"+INF\"/>"),
              regression(mf("x"))),
         {});
  expect("attribute-plus-inf-lower", "D11: +inf is not an xs:double literal",
         pmml(field("x", "double", "continuous",
                    "<Interval closure=\"closedOpen\" leftMargin=\"0\" rightMargin=\"+inf\"/>"),
              regression(mf("x"))),
         {"E-ATTRIBUTE-MALFORMED"});
  expect("constant-typed-malformed", "a typed Constant's text is a value of its dataType",
         in_model(derived("u", "double", call("+", constant("2.5", "integer") + ref("x")))), {"E-VALUE-MALFORMED"});
  expect("constant-untyped-blank-is-string",
         "pmml-4-4.xsd: Constant extends xs:string (whiteSpace preserve); \"The presence of any non-numeric "
         "characters ... will result in the Constant being treated as a string\"; §2.5 no arithmetic on string",
         in_model(derived("u", "double", call("+", constant(" 1") + ref("x")))), {"E-TYPE-PARAM"});
  expect("constant-untyped-blank-concat", "an untyped \" 1\" is the string \" 1\"",
         in_model(derived("u", "string", call("concat", constant(" 1") + constant("x")), "categorical")), {});
  expect("constant-typed-blank-collapsed", "xs:double whiteSpace collapse: a typed \" 1 \" is 1",
         in_model(derived("u", "double", call("+", constant(" 1 ", "double") + ref("x")))), {});
  expect("constant-typed-blanks-only",
         "\"If the content is empty\" is the xs:string content: blanks are not empty, and collapse to \"\", "
         "outside xs:double",
         in_model(derived("u", "double", call("+", constant(" ", "double") + ref("x")))), {"E-VALUE-MALFORMED"});
  expect("constant-typed-empty-missing",
         "\"If the content is empty ... unless dataType is something besides \"string\", ... a missing value\"",
         in_model(derived("u", "double", call("+", constant("", "double") + ref("x")))), {});
  expect("constant-overflow", "§3.4: \"integer beyond int64 -> load error\" (D4)",
         in_model(derived("u", "double", call("+", constant("99999999999999999999") + ref("x")))),
         {"E-VALUE-MALFORMED"});
  expect("constant-inherits-boolean", "\"the Constant will inherit the dataType specified in the ParameterField\" (S2)",
         in_model(derived("u", "string", call("if", constant("true") + constant("a") + constant("b")), "categorical") +
                  derived("v", "boolean", call("not", constant("1")), "categorical")),
         {});
  expect("constant-inherits-malformed", "S2: the inherited type reads the text",
         in_model(derived("v", "boolean", call("not", constant("yes")), "categorical")), {"E-VALUE-MALFORMED"});
  expect("constant-no-inherit-and",
         "S2 needs a ParameterField dataType: and \"takes a variable number of fields as parameters\" (no "
         "ParameterField), so an untyped \"true\" is inferred, a string (\"any non-numeric characters\")",
         in_model(derived("v", "boolean", call("and", constant("true") + ref("b")), "categorical")),
         {"E-TYPE-BOOLEAN-MIXED"});
  expect("constant-missing-untyped",
         "\"If the missing attribute is true, the constant will be taken as a missing value, regardless of the "
         "content\": an untyped overflow is not read",
         in_model(derived("u", "double",
                          call("+", "<Constant missing=\"true\">99999999999999999999</Constant>" + ref("x")))),
         {});

  // ---- functions (§4.2)
  expect("arity", "BuiltinFunctions.html: + \"have two parameters\"",
         in_model(derived("u", "double", call("+", ref("x")))), {"E-ARITY"});
  // P2.8b2: the counts the engine's own table got wrong, and Extension*.
  expect("arity-concat-one", "BuiltinFunctions.html: concat of \"two or more parameters\"",
         in_model(derived("u", "string", call("concat", ref("s")), "categorical")), {"E-ARITY"});
  expect("arity-if-four", "BuiltinFunctions.html: if \"THEN part is required\", \"ELSE part is optional\"",
         in_model(derived("u", "double", call("if", constant("true") + ref("x") + ref("x") + ref("x")))), {"E-ARITY"});
  expect("arity-extension-not-counted", "pmml-4-4.xsd Apply: Extension*, then EXPRESSION* (B25)",
         in_model(derived("u", "double", call("+", "<Extension name=\"e\" value=\"v\"/>" + ref("x")))), {"E-ARITY"});
  expect("arity-extension-two", "pmml-4-4.xsd Apply: Extension*, then EXPRESSION* (B25)",
         in_model(derived("u", "double", call("+", "<Extension name=\"e\" value=\"v\"/>" + ref("x") + ref("x")))), {});
  expect("unknown-function", "FieldScope.html: fields that \"apply undefined functions are not valid PMML\"",
         in_model(derived("u", "double", call("log", ref("x")))), {"E-FUNCTION-UNKNOWN"});
  expect("order-string-number", "§2.7: string x number ordering is a load error (P2.7)",
         in_model(derived("u", "boolean", call("lessThan", ref("s") + constant("1")), "categorical")),
         {"E-TYPE-ORDER-MIXED"});
  expect("equal-string-number", "§2.7 D2: string x number equality compares text",
         in_model(derived("u", "boolean", call("equal", ref("s") + constant("1")), "categorical")), {});
  expect("boolean-mixed", "Functions.html: boolean \"can not be mixed with other types\" (Q7)",
         in_model(derived("u", "boolean", call("equal", ref("b") + constant("1")), "categorical") +
                  derived("v", "double", call("+", ref("b") + constant("1")))),
         {"E-TYPE-BOOLEAN-MIXED", "E-TYPE-BOOLEAN-MIXED"});
  // P6.21 (B73): an if of a boolean and a string or number branch is typed
  // where its value is taken as a string, and has no common type elsewhere.
  expect("if-boolean-mixed-string",
         "Functions.html: boolean can not be mixed \"without explicitly defining the expected output dataType\": "
         "a string DerivedField, concat, a string parameter and the branch of such an if define it (P6.21)",
         in_model(derived("u", "string", call("if", ref("b") + ref("s") + ref("b")), "categorical") +
                  derived("v", "string", call("concat", call("if", ref("b") + ref("x") + ref("b")) + constant("|")),
                          "categorical") +
                  derived("w", "integer", call("stringLength", call("if", ref("b") + ref("s") + ref("b")))) +
                  derived("t", "string",
                          call("if", ref("b") + call("if", ref("b") + ref("s") + ref("b")) + ref("s")),
                          "categorical")),
         {});
  expect("if-boolean-mixed-other",
         "Functions.html: boolean \"can not be mixed with other types\" where no declaration takes the value as a "
         "string: a double DerivedField, an operand of + (Q7, P6.21)",
         in_model(derived("u", "double", call("if", ref("b") + ref("x") + ref("b"))) +
                  derived("v", "string", call("+", call("if", ref("b") + ref("x") + ref("b")) + ref("x")),
                          "categorical")),
         {"E-TYPE-BOOLEAN-MIXED", "E-TYPE-BOOLEAN-MIXED"});
  {
    // P6.70 (B75, decision (35b)): an OutputField without dataType, or the
    // condition of an if, does not take the value as a string either; the
    // engine refuses each with the same message (boolean_mixed_if_refused).
    const std::string p70 =
        "Functions.html: boolean \"can not be mixed with other types\" \"without explicitly defining the expected "
        "output dataType\" (P6.70, B75)";
    const auto output = [](const std::string& expression) {
      return pmml(kNum, regression(kMining, "<Output><OutputField name=\"o\" feature=\"transformedValue\">" +
                                                expression + "</OutputField></Output>"));
    };
    const std::string untyped = output(call("if", ref("b") + ref("s") + ref("b")));
    const auto if_line = static_cast<std::uint32_t>(
        1 + std::count(untyped.begin(), untyped.begin() + untyped.find("<Apply function=\"if\""), '\n'));
    expect("p6.70-if-boolean-mixed-untyped-output", p70, untyped, {"E-TYPE-BOOLEAN-MIXED", "W-OUTPUT-NO-DATATYPE"});
    engine_message("p6.70-if-boolean-mixed-untyped-output-message", untyped, if_line,
                   "THEN is string and ELSE is boolean: no common type (Functions.html: boolean \"can not be mixed "
                   "with other types\" \"without explicitly defining the expected output dataType\", and no string "
                   "position defines it here; Q7; D7, P6.21, P6.70)",
                   "E-TYPE-BOOLEAN-MIXED");
    expect("p6.70-if-boolean-mixed-condition", p70,
           output(call("if", call("if", ref("b") + ref("x") + ref("b")) + ref("s") + ref("s"))),
           {"E-TYPE-BOOLEAN-MIXED", "W-OUTPUT-NO-DATATYPE"});
    expect("p6.70-if-boolean-mixed-untyped-output-no-mix", p70, output(call("if", ref("b") + ref("s") + ref("x"))),
           {"W-OUTPUT-NO-DATATYPE"});
  }
  expect("integer-param","Functions.html: \"a double expression can not be implicitly cast as an integer\"",
         in_model(derived("u", "string", call("substring", ref("s") + ref("x") + constant("2")), "categorical")),
         {"E-TYPE-PARAM"});
  expect("narrowing-derived", "§2.6, Q2: an integer DerivedField over a double (B17)",
         in_model(derived("u", "integer", call("*", ref("x") + constant("1.0")))), {"W-CAST-NARROWING"});
  // P4.7: a TD FieldRef to a field a MiningField widens reads the widened
  // slot (FieldScope.html: instantiated TD fields "can only reference:
  // MiningFields from the MiningSchema of that model element"), and the
  // binder knows it before the TD's bodies are checked, as the engine does
  // (the pre-pass, Binder::note_widened_sources): the same model with the
  // field in LocalTransformations reports the same narrowing.
  const std::string kWidenI = mf("x") + mf("i", "missingValueReplacement=\"2.5\"") + mf("y", "usageType=\"target\"");
  expect("td-widened-slot", "§3.4 N3/D22 + FieldScope.html: a TD FieldRef reads the widened MiningField",
         pmml(kNum, td(derived("u", "integer", ref("i"))) + regression(kWidenI)),
         {"W-CAST-NARROWING", "W-SLOT-WIDENED"});
  expect("lt-widened-slot", "§3.4 N3/D22: a LocalTransformations FieldRef reads the widened MiningField",
         pmml(kNum, regression(kWidenI, lt(derived("u", "integer", ref("i"))))),
         {"W-CAST-NARROWING", "W-SLOT-WIDENED"});
  expect("td-unwidened-slot", "§3.4: no widening, an integer TD FieldRef",
         pmml(kNum, td(derived("u", "integer", ref("i"))) + regression(kMining)), {});
  expect("td-widened-slot-segment", "§3.4 N3/D22: a segment model's MiningField widens the DataField it reads",
         pmml(kNum, td(derived("u", "integer", ref("i"))) +
                        "<MiningModel functionName=\"regression\">\n<MiningSchema>" + kMining +
                        "</MiningSchema>\n<Segmentation multipleModelMethod=\"sum\"><Segment><True/>" +
                        regression(kWidenI) + "</Segment></Segmentation>\n</MiningModel>\n"),
         {"W-CAST-NARROWING", "W-SLOT-WIDENED"});
  expect("if-static-type", "D7: if has the common type of THEN and ELSE (B19)",
         in_model(derived("u", "integer",
                          call("if", call("greaterThan", ref("x") + constant("0")) + ref("i") + constant("1.5")))),
         {"W-CAST-NARROWING"});
  expect("lossy-float", "§2.6: double -> float rounds",
         in_model(derived("u", "float", call("*", ref("x") + constant("2")))), {"W-CAST-LOSSY"});
  expect("new-functions-typed", "§4.2 rows: and, or, formatNumber, isValid",
         in_model(derived("u", "boolean",
                          call("and", call("lessThan", ref("x") + constant("1")) + call("isValid", ref("x"))),
                          "categorical") +
                  derived("v", "string", call("formatNumber", ref("x") + constant("%.2f")), "categorical")),
         {});
  expect("isvalid-fieldref", "BuiltinFunctions.html isValid: ParameterField name=\"field\"",
         in_model(derived("u", "boolean", call("isValid", constant("1")), "categorical")), {"E-TYPE-PARAM"});
  expect("round-is-integer", "BuiltinFunctions.html: \"Functions floor, ceil, and round return an integer\"",
         in_model(derived("u", "integer", call("round", ref("x")))), {});
  expect("apply-mapmissingto", "§3.4: Apply mapMissingTo \"parsed as the Apply's result type\"",
         in_model(derived("u", "integer", call("round", ref("x"), "mapMissingTo=\"x\""))), {"E-VALUE-MALFORMED"});
  expect("apply-extension", "B25: \"children after Extension*\"",
         in_model(derived("u", "double", call("+", "<Extension name=\"e\"/>" + ref("x") + ref("x")))), {});

  // ---- predicates and document text (§3.4 K1)
  expect("k1-double-text", "§3.4 rule 2: integer field, \"33.0\" read as double (D22)",
         pmml(kNum, tree(kTree, "<SimplePredicate field=\"i\" operator=\"lessOrEqual\" value=\"33.0\"/>")),
         {"W-TEXT-WIDENED"});
  expect("k1-malformed", "§3.4 rule 3: non-numeric text on a numeric field",
         pmml(kNum, tree(kTree, "<SimplePredicate field=\"i\" operator=\"equal\" value=\"abc\"/>")),
         {"E-VALUE-MALFORMED"});
  expect("k1-boolean", "XSD boolean lexical space {true, false, 1, 0} (D11)",
         pmml(kNum, tree(kTree, "<SimplePredicate field=\"b\" operator=\"equal\" value=\"TRUE\"/>")),
         {"E-VALUE-MALFORMED"});
  expect("predicate-ismissing-value", "TreeModel.html: with isMissing \"the attribute value must not appear\"",
         pmml(kNum, tree(kTree, "<SimplePredicate field=\"x\" operator=\"isMissing\" value=\"1\"/>")), {"E-FORBIDDEN"});
  expect("predicate-value-required", "TreeModel.html: \"With all other operators ... the attribute value is required\"",
         pmml(kNum, tree(kTree, "<SimplePredicate field=\"x\" operator=\"lessThan\"/>")), {"E-REQUIRED"});
  expect("order-categorical",
         "DataDictionary.html: \"Categorical field values can only be tested for equality\" (P6.22, decided "
         "2026-11-21 (9k): a load error; Q6 had made it a warning)",
         pmml(kNum, tree(kTree, "<SimplePredicate field=\"s\" operator=\"lessThan\" value=\"a\"/>")),
         {"E-CATEGORICAL-ORDERING"});
  // P6.22: the field the model reads, by the binding the reference resolves
  // to (as D47): either operand of a built-in, a MiningField's optype over
  // the DataField's, a DerivedField's and an OutputField's declared optype;
  // equality, an expression of the field and an OutputField without optype
  // are no ordering of a categorical field.
  {
    const std::string cat = kNum + field("ci", "integer", "categorical");
    const auto out = [&](const std::string& mining, const std::string& expr, const std::string& extra = "",
                         const std::string& outputs = "") {
      return pmml(cat, regression(kMining + mining,
                                  extra + "<Output>" + outputs +
                                      "<OutputField name=\"t\" dataType=\"boolean\" feature=\"transformedValue\">" +
                                      expr + "</OutputField></Output>"));
    };
    expect("categorical-ordering-apply", "DataDictionary.html: categorical \"can only be tested for equality\"",
           out(mf("ci"), call("lessOrEqual", ref("ci") + constant("2"))), {"E-CATEGORICAL-ORDERING"});
    expect("categorical-ordering-apply-right", "P6.22: either operand (JPMML 1.7.7 tests its first only)",
           out(mf("ci"), call("greaterThan", constant("2") + ref("ci"))), {"E-CATEGORICAL-ORDERING"});
    expect("categorical-ordering-same-field", "P6.22: one error for the field on both sides",
           out(mf("ci"), call("lessThan", ref("ci") + ref("ci"))), {"E-CATEGORICAL-ORDERING"});
    expect("categorical-ordering-mining-override",
           "MiningSchema.html: optype \"overrides the corresponding value in the DataField\"",
           out(mf("ci", "optype=\"ordinal\""), call("lessThan", ref("ci") + constant("2"))), {});
    expect("categorical-ordering-mining-made",
           "MiningSchema.html: optype \"overrides the corresponding value in the DataField\"",
           pmml(cat, regression(mf("x") + mf("i", "optype=\"categorical\"") + mf("y", "usageType=\"target\""),
                                "<Output><OutputField name=\"t\" dataType=\"boolean\" feature=\"transformedValue\">" +
                                    call("lessThan", ref("i") + constant("2")) + "</OutputField></Output>")),
           {"E-CATEGORICAL-ORDERING"});
    expect("categorical-ordering-derived", "Transformations.html: a DerivedField's declared optype",
           out(mf("ci"), call("lessThan", ref("d") + constant("2")), lt(derived("d", "integer", ref("i"), "categorical"))),
           {"E-CATEGORICAL-ORDERING"});
    expect("categorical-ordering-output", "Output.html: an OutputField's declared optype",
           out(mf("ci"), call("lessThan", ref("q") + constant("2")), "",
               "<OutputField name=\"q\" optype=\"categorical\" dataType=\"integer\" feature=\"transformedValue\">" +
                   ref("i") + "</OutputField>"),
           {"E-CATEGORICAL-ORDERING"});
    expect("categorical-ordering-output-no-optype", "P6.22: an OutputField without optype is no categorical field",
           out(mf("ci"), call("lessThan", ref("q") + constant("2")), "",
               "<OutputField name=\"q\" dataType=\"integer\" feature=\"transformedValue\">" + ref("ci") +
                   "</OutputField>"),
           {});
    expect("categorical-ordering-equal", "DataDictionary.html: categorical values \"can only be tested for equality\"",
           out(mf("ci"), call("equal", ref("ci") + constant("2"))), {});
    expect("categorical-ordering-expression", "P6.22: an expression of the field is no field operand",
           out(mf("ci"), call("lessThan", call("+", ref("ci") + constant("0")) + constant("2"))), {});
    // An error, not Q6's warning, in the words the engine throws.
    const Binder b(out(mf("ci"), call("lessThan", ref("ci") + constant("2"))));
    const auto& all = b.diagnostics().all();
    check(all.size() == 1 && all[0].severity == cpmml::bind::Severity::Error &&
              all[0].message ==
                  "Apply \"lessThan\" in OutputField \"t\": Apply \"lessThan\": categorical field \"ci\" cannot be ordered (DataDictionary.html: \"Categorical "
                  "field values can only be tested for equality, while ordinal field values in addition have an "
                  "order defined\"; P6.22)",
          "categorical-ordering-severity", "P6.22: E-CATEGORICAL-ORDERING is an error\n" + dump(b));
    // Decision (10m): a TransformationDictionary DerivedField ordering a
    // DataField is checked by each model element with a MiningField of the
    // field, in that model's view (view_of); one error per such model.
    // P6.38, decision (13v): only a model element that references the
    // DerivedField instantiates it (FieldScope.html: "DerivedFields from the
    // TransformationDictionary which are not referenced (directly or
    // transitively) in a model are not instantiated in that model element"):
    // `oe`, an OutputField reading e, is the reference. A model that
    // references e without a MiningField of one of its inputs instantiates
    // it reading a DataField it does not mine (W-SCOPE-IMPLICIT, Q3) and the
    // engine drops it (B14): no ordering is evaluated.
    const std::string oe = "<Output><OutputField name=\"oe\" dataType=\"boolean\" feature=\"transformedValue\">" +
                           ref("e") + "</OutputField></Output>";
    const std::string td_lt = td(derived("e", "boolean", call("lessThan", ref("ci") + constant("2")), "categorical"));
    const std::string td_li = td(derived("e", "boolean", call("lessThan", ref("i") + constant("2")), "categorical"));
    expect("categorical-ordering-td", "DataDictionary.html: categorical \"can only be tested for equality\"",
           pmml(cat, td_lt + regression(kMining + mf("ci"), oe)), {"E-CATEGORICAL-ORDERING"});
    expect("categorical-ordering-td-unreferenced",
           "P6.38 (13v): a model that does not reference the DerivedField does not instantiate it",
           pmml(cat, td_lt + regression(kMining + mf("ci"))), {});
    expect("categorical-ordering-td-mining-continuous",
           "P6.22 (10m): the evaluating model's MiningField \"overrides the corresponding value in the DataField\"",
           pmml(cat, td_lt + regression(kMining + mf("ci", "optype=\"continuous\""), oe)), {});
    expect("categorical-ordering-td-mining-made",
           "P6.22 (10m): the evaluating model's MiningField \"overrides the corresponding value in the DataField\"",
           pmml(cat,
                td_li + regression(mf("x") + mf("i", "optype=\"categorical\"") + mf("y", "usageType=\"target\""), oe)),
           {"E-CATEGORICAL-ORDERING"});
    expect("categorical-ordering-td-not-evaluated",
           "P6.22 (10m): a model without a MiningField of the field does not evaluate the DerivedField",
           pmml(cat, td_lt + regression(kMining, oe)), {"W-SCOPE-IMPLICIT"});
    expect("categorical-ordering-td-two-models", "P6.22 (10m): one error per model that reads the field as categorical",
           pmml(cat, td_lt + regression(kMining + mf("ci"), oe, "m1") +
                         regression(kMining + mf("ci", "optype=\"continuous\""), oe, "m2") +
                         regression(kMining + mf("ci", "optype=\"categorical\""), oe, "m3") +
                         regression(kMining + mf("ci"), "", "m4")),
           {"E-CATEGORICAL-ORDERING", "E-CATEGORICAL-ORDERING"});
    const auto segment = [&](const std::string& parent_ci, const std::string& segment_ci) {
      return pmml(cat,
                  td_lt + "<MiningModel functionName=\"regression\">\n<MiningSchema>" + kMining + mf("ci", parent_ci) +
                      "</MiningSchema>\n<Segmentation multipleModelMethod=\"selectFirst\">"
                      "<Segment id=\"s1\"><True/>" +
                      regression(kMining + mf("ci", segment_ci), oe) + "</Segment></Segmentation>\n</MiningModel>\n");
    };
    expect("categorical-ordering-td-segment-inherits",
           "P6.22 (10m): a segment MiningField without optype has its parent's",
           segment("optype=\"continuous\"", ""), {});
    expect("categorical-ordering-td-segment-override",
           "P6.22 (10m): the segment's MiningField \"overrides the corresponding value\"",
           segment("optype=\"continuous\"", "optype=\"categorical\""), {"E-CATEGORICAL-ORDERING"});
    // The model evaluates the DerivedField by the engine's rule
    // (bind/evaluation_order.h, core/dagbuilder.h): every input, followed
    // through other DerivedFields, is a MiningField of the model. A model
    // with a MiningField of ci but not of the other input x drops it.
    const std::string mining_ci_no_x = mf("i") + mf("s") + mf("b") + mf("y", "usageType=\"target\"") + mf("ci");
    const std::string td_two = td(derived("e", "boolean", call("lessThan", ref("ci") + ref("x")), "categorical"));
    expect("categorical-ordering-td-two-inputs-one-missing",
           "P6.22 (10m): a model whose MiningSchema lacks an input of the DerivedField does not evaluate it",
           pmml(cat, td_two + regression(mining_ci_no_x, oe)), {"W-SCOPE-IMPLICIT"});
    expect("categorical-ordering-td-two-inputs", "P6.22 (10m): both inputs are MiningFields: evaluated, the error",
           pmml(cat, td_two + regression(kMining + mf("ci"), oe)), {"E-CATEGORICAL-ORDERING"});
    // Through another DerivedField: e reads ci and h, h reads x.
    const std::string td_chain = td(derived("h", "double", ref("x")) +
                                    derived("e", "boolean", call("lessThan", ref("ci") + ref("h")), "categorical"));
    expect("categorical-ordering-td-chain-missing",
           "P6.22 (10m): an input missing through another DerivedField drops the DerivedField",
           pmml(cat, td_chain + regression(mining_ci_no_x, oe)), {"W-SCOPE-IMPLICIT"});
    expect("categorical-ordering-td-chain", "P6.22 (10m): the chain's inputs are MiningFields: the error",
           pmml(cat, td_chain + regression(kMining + mf("ci"), oe)), {"E-CATEGORICAL-ORDERING"});
    expect("categorical-ordering-td-chain-unreferenced",
           "P6.38 (13v): neither e nor h is referenced: neither is instantiated",
           pmml(cat, td_chain + regression(kMining + mf("ci"))), {});
    // A LocalTransformations DerivedField of the same name is the one the
    // model evaluates, not the TD's (W-NAME-SHADOWS-TD).
    expect("categorical-ordering-td-shadowed", "P6.22 (10m): the model evaluates its LocalTransformations field",
           pmml(cat, td_lt + regression(kMining + mf("ci"), oe + lt(derived("e", "boolean", constant("true"))))),
           {"W-NAME-SHADOWS-TD"});
    // A TD DerivedField operand is read in the evaluating model's view too:
    // f = FieldRef(i), categorical, e = lessThan(f, 2); a model without a
    // MiningField of i drops f and so e (fixture
    // fix_compare_categorical_td_operand_not_mining); with i, the error.
    const std::string td_f = td(derived("f", "integer", ref("i"), "categorical") +
                                derived("e", "boolean", call("lessThan", ref("f") + constant("2")), "categorical"));
    const std::string mining_no_i = mf("x") + mf("s") + mf("b") + mf("y", "usageType=\"target\"") + mf("ci");
    expect("categorical-ordering-td-operand-not-evaluated",
           "P6.22 (10m): a model that drops the TD DerivedField operand does not evaluate the ordering",
           pmml(cat, td_f + regression(mining_no_i, oe)), {"W-SCOPE-IMPLICIT"});
    expect("categorical-ordering-td-operand", "P6.22 (10m): a categorical TD DerivedField operand, evaluated",
           pmml(cat, td_f + regression(kMining + mf("ci"), oe)), {"E-CATEGORICAL-ORDERING"});
    // A LocalTransformations DerivedField f shadows the TD's f that e reads:
    // the model computes its own f into the slot, so its optype decides
    // (fixture fix_compare_categorical_td_operand_shadowed).
    const auto td_cf = [&](const std::string& optype) {
      return td(derived("f", "integer", ref("i"), optype) +
                derived("e", "boolean", call("lessThan", ref("ci") + ref("f")), "categorical"));
    };
    const auto local_f = [&](const std::string& optype) {
      return lt(derived("f", "integer", "<Constant dataType=\"integer\">2</Constant>", optype));
    };
    expect(
        "categorical-ordering-td-operand-shadowed",
        "P6.22 (10m): the model's LocalTransformations f, ordinal, shadows the categorical TD f",
        pmml(cat, td_cf("categorical") + regression(kMining + mf("ci", "optype=\"ordinal\""), oe + local_f("ordinal"))),
        {"W-NAME-SHADOWS-TD"});
    expect("categorical-ordering-td-operand-shadowed-categorical",
           "P6.22 (10m): the model's LocalTransformations f, categorical, shadows the continuous TD f",
           pmml(cat, td_cf("continuous") +
                         regression(kMining + mf("ci", "optype=\"ordinal\""), oe + local_f("categorical"))),
           {"W-NAME-SHADOWS-TD", "E-CATEGORICAL-ORDERING"});
    // The shadowed TD f reads i, which this model does not mine; the model
    // evaluates its own f, so instantiating e reads no TD f and no i: no
    // W-SCOPE-IMPLICIT (fixture fix_compare_categorical_td_operand_shadowed).
    expect("categorical-ordering-td-operand-shadowed-no-implicit",
           "P6.22: a TD DerivedField shadowed by the model's LocalTransformations field is not instantiated there",
           pmml(cat, td_cf("categorical") +
                         regression(mf("x") + mf("s") + mf("b") + mf("y", "usageType=\"target\"") +
                                        mf("ci", "optype=\"ordinal\""),
                                    local_f("ordinal") +
                                        "<Output><OutputField name=\"oe\" dataType=\"boolean\" "
                                        "feature=\"transformedValue\">" +
                                        ref("e") + "</OutputField></Output>")),
           {"W-NAME-SHADOWS-TD"});
  }
  expect("ordinal-string-no-values", "DataDictionary.html: ordinal strings \"must always specify the order\" (Q6)",
         pmml(kNum + field("o", "string", "ordinal"),
              tree(kTree + mf("o"), "<SimplePredicate field=\"o\" operator=\"lessThan\" value=\"a\"/>")),
         {"W-ORDINAL-STRING-NO-VALUES"});
  expect("ordinal-string-values", "DataDictionary.html: \"the sequence defines the ascending order\"",
         pmml(kNum + field("o", "string", "ordinal", "<Value value=\"a\"/><Value value=\"b\"/>"),
              tree(kTree + mf("o"), "<SimplePredicate field=\"o\" operator=\"lessThan\" value=\"b\"/>")),
         {});
  // D47 (P6.9): a document string outside an ordinal field's Values has no
  // place in the order "the sequence defines" (DataDictionary.html).
  {
    const std::string ord = kNum + field("o", "string", "ordinal", "<Value value=\"a\"/><Value value=\"b\"/>");
    const std::string ord_mining = kMining + mf("o");
    const auto out = [&](const std::string& expr) {
      return pmml(ord, regression(ord_mining,
                                  "<Output><OutputField name=\"t\" dataType=\"boolean\" "
                                  "feature=\"transformedValue\">" +
                                      expr + "</OutputField></Output>"));
    };
    expect("ordinal-value-unknown-predicate", "DataDictionary.html: \"the sequence defines the ascending order\" (D47)",
           pmml(ord, tree(kTree + mf("o"), "<SimplePredicate field=\"o\" operator=\"lessThan\" value=\"c\"/>")),
           {"E-ORDINAL-VALUE-UNKNOWN"});
    expect("ordinal-value-equal-predicate", "equality needs no order (D47 is an ordering's)",
           pmml(ord, tree(kTree + mf("o"), "<SimplePredicate field=\"o\" operator=\"equal\" value=\"c\"/>")), {});
    expect("ordinal-value-unknown-apply", "DataDictionary.html: \"the sequence defines the ascending order\" (D47)",
           out(call("greaterThan", ref("o") + constant("c", "string"))), {"E-ORDINAL-VALUE-UNKNOWN"});
    expect("ordinal-value-unknown-apply-left", "D47: a Constant on the left, untyped",
           out(call("lessOrEqual", constant("A") + ref("o"))), {"E-ORDINAL-VALUE-UNKNOWN"});
    expect("ordinal-value-known-apply", "DataDictionary.html: \"the sequence defines the ascending order\"",
           out(call("lessThan", ref("o") + constant("b", "string"))), {});
    expect("ordinal-value-missing-constant", "Transformations.html: a missing Constant has no value to place",
           out(call("lessThan", ref("o") + "<Constant dataType=\"string\" missing=\"true\">c</Constant>")), {});
    expect("ordinal-value-isin", "isIn is equality (D47 is an ordering's)",
           out(call("isIn", ref("o") + constant("c", "string"))), {});
    expect("ordinal-value-mining-optype",
           "MiningSchema.html: the optype \"overrides\"; the order is the DataField's Values",
           pmml(ord + field("k", "string", "categorical", "<Value value=\"a\"/>"),
                tree(kTree + mf("k", "optype=\"ordinal\""),
                     "<SimplePredicate field=\"k\" operator=\"lessThan\" value=\"b\"/>")),
           {"E-ORDINAL-VALUE-UNKNOWN"});
  }
  // P6.12: the Values order an ordinal field of any type; D47 applies to a
  // number by its value (the integer Values 3, 1, 2).
  {
    const std::string ord = kNum + field("oi", "integer", "ordinal",
                                         "<Value value=\"3\"/><Value value=\"1\"/><Value value=\"2\"/>");
    const std::string ord_mining = kMining + mf("oi");
    const auto out = [&](const std::string& expr) {
      return pmml(ord, regression(ord_mining,
                                  "<Output><OutputField name=\"t\" dataType=\"boolean\" "
                                  "feature=\"transformedValue\">" +
                                      expr + "</OutputField></Output>"));
    };
    expect("ordinal-number-unknown-predicate",
           "DataDictionary.html: \"the sequence defines the ascending order on the respective field\" (D47, P6.12)",
           pmml(ord, tree(kTree + mf("oi"), "<SimplePredicate field=\"oi\" operator=\"lessThan\" value=\"2.5\"/>")),
           {"E-ORDINAL-VALUE-UNKNOWN", "W-TEXT-WIDENED"});
    expect("ordinal-number-known-predicate", "P6.12: the value 2.0 is the Value 2 (§3.4 K1 rule 2)",
           pmml(ord, tree(kTree + mf("oi"), "<SimplePredicate field=\"oi\" operator=\"lessThan\" value=\"2.0\"/>")),
           {"W-TEXT-WIDENED"});
    expect("ordinal-number-unknown-apply", "D47, P6.12: a Constant outside the Values, untyped, on the left",
           out(call("lessThan", constant("5") + ref("oi"))), {"E-ORDINAL-VALUE-UNKNOWN"});
    expect("ordinal-number-known-apply", "P6.12: the double Constant 1.0 is the Value 1",
           out(call("lessThan", ref("oi") + constant("1.0", "double"))), {});
    expect("ordinal-number-equal-apply", "equality needs no order (D47 is an ordering's)",
           out(call("equal", ref("oi") + constant("5", "integer"))), {});
    expect("ordinal-number-no-values",
           "DataDictionary.html: \"If no Value elements are given, the order is always assumed to be the ascending "
           "order of the representation type\"",
           pmml(kNum + field("ni", "integer", "ordinal"),
                tree(kTree + mf("ni"), "<SimplePredicate field=\"ni\" operator=\"lessThan\" value=\"5\"/>")),
           {});
    // A DerivedField's Value that is no value of its type takes no place in
    // the order, with a warning (the document loads, P6.12 strictness); D47
    // then reads the remaining Values (3, 2): the Constant 2 is one, 1 not.
    const std::string k = td(derived("k", "integer",
                                     ref("i") + "<Value value=\"3\"/><Value value=\"abc\"/><Value value=\"2\"/>",
                                     "ordinal"));
    const auto kout = [&](const std::string& expr) {
      return pmml(kNum, k + regression(kMining,
                                       "<Output><OutputField name=\"t\" dataType=\"boolean\" "
                                       "feature=\"transformedValue\">" +
                                           expr + "</OutputField></Output>"));
    };
    expect("ordinal-derived-value-not-of-type",
           "a Value that is no value of the field's type is no value of the field (P6.12, D51; warning)",
           kout(call("lessThan", ref("k") + constant("2", "integer"))), {"W-VALUE-NOT-OF-TYPE"});
    expect("ordinal-derived-value-not-of-type-unknown",
           "D47 over the Values that remain (3, 2): the Constant 1 has no place",
           kout(call("lessThan", ref("k") + constant("1", "integer"))),
           {"W-VALUE-NOT-OF-TYPE", "E-ORDINAL-VALUE-UNKNOWN"});
  }
  // P6.15 (B68, D56): a DataField's invalid Value that is no value of its
  // type is no value of the field (the document loads, with a warning); a
  // valid one stays a load error ("the set of Value elements completely
  // defines the set of valid values"); a missing marker is text (§2.8).
  expect("datafield-invalid-value-not-of-type",
         "DataDictionary.html: the complement set holds no value outside the type (P6.15, B68; warning)",
         pmml(kNum + field("iv", "integer", "categorical", "<Value value=\"abc\" property=\"invalid\"/>"),
              regression(kMining + mf("iv"))),
         {"W-VALUE-NOT-OF-TYPE"});
  expect("datafield-invalid-value-boolean", "XSD boolean lexical space {true, false, 1, 0} (P6.15, B68)",
         pmml(kNum + field("bv", "boolean", "categorical", "<Value value=\"maybe\" property=\"invalid\"/>"),
              regression(kMining + mf("bv"))),
         {"W-VALUE-NOT-OF-TYPE"});
  expect("datafield-valid-value-not-of-type",
         "DataDictionary.html: \"the set of Value elements completely defines the set of valid values\" (D56)",
         pmml(kNum + field("iv", "integer", "ordinal", "<Value value=\"3\"/><Value value=\"abc\"/>"),
              regression(kMining + mf("iv"))),
         {"E-VALUE-MALFORMED"});
  expect("datafield-missing-value-not-of-type", "§2.8: a missing marker is matched as text first",
         pmml(kNum + field("iv", "integer", "continuous", "<Value value=\"abc\" property=\"missing\"/>"),
              regression(kMining + mf("iv"))),
         {});
  // A BayesInput's DerivedField (P6.16, D57). NaiveBayes.html: "BayesInput
  // may also be used to define how continuous values are encoded as discrete
  // bins. (Discretization is achieved using DerivedField; only the Discretize
  // mapping for DerivedField may be invoked here)"; "Element DerivedField can
  // only be used in conjunction with PairCounts".
  {
    const auto nb = [](const std::string& field, const std::string& body) {
      return pmml(kNum, "<NaiveBayesModel functionName=\"classification\" threshold=\"0.001\">\n<MiningSchema>" +
                            mf("x") + mf("i") + mf("s") + mf("c", "usageType=\"target\"") +
                            "</MiningSchema>\n<BayesInputs><BayesInput fieldName=\"" + field + "\">" + body +
                            "</BayesInput></BayesInputs>\n<BayesOutput fieldName=\"c\"><TargetValueCounts>"
                            "<TargetValueCount value=\"a\" count=\"1\"/></TargetValueCounts></BayesOutput>\n"
                            "</NaiveBayesModel>\n");
    };
    const auto discretize = [](const std::string& f) {
      return "<DerivedField optype=\"categorical\" dataType=\"string\"><Discretize field=\"" + f +
             "\"><DiscretizeBin binValue=\"lo\"><Interval closure=\"openOpen\" rightMargin=\"1\"/>"
             "</DiscretizeBin></Discretize></DerivedField>";
    };
    const std::string pairs =
        "<PairCounts value=\"lo\"><TargetValueCounts><TargetValueCount value=\"a\" count=\"1\"/>"
        "</TargetValueCounts></PairCounts>";
    expect("bayes-derived-discretize", "NaiveBayes.html: a Discretize DerivedField with PairCounts (P6.16)",
           nb("x", discretize("x") + pairs), {});
    expect("bayes-derived-not-discretize",
           "NaiveBayes.html: \"only the Discretize mapping for DerivedField may be invoked here\" (D57)",
           nb("s", "<DerivedField optype=\"categorical\" dataType=\"string\">" + call("uppercase", ref("s")) +
                       "</DerivedField>" + pairs),
           {"W-BAYES-DERIVED"});
    expect("bayes-derived-other-field", "NaiveBayes.html: the DerivedField encodes the BayesInput's field (D57)",
           nb("x", discretize("i") + pairs), {"W-BAYES-DERIVED"});
    expect("bayes-derived-target-value-stats",
           "NaiveBayes.html: \"Element DerivedField can only be used in conjunction with PairCounts\"",
           nb("x", discretize("x") + "<TargetValueStats><TargetValueStat value=\"a\"><GaussianDistribution mean=\"0\" "
                                     "variance=\"1\"/></TargetValueStat></TargetValueStats>"),
           {"W-BAYES-DERIVED"});
    // P6.31 (B86, D71): a TargetValueStat of no BayesOutput class. NaiveBayes.html:
    // "a TargetValueCount whose count is zero may be omitted", so the class has
    // the prior 0; not read, with a warning.
    const auto stats = [](const std::string& cls) {
      return "<TargetValueStats><TargetValueStat value=\"a\"><GaussianDistribution mean=\"0\" variance=\"1\"/>"
             "</TargetValueStat><TargetValueStat value=\"" +
             cls + "\"><PoissonDistribution mean=\"2\"/></TargetValueStat></TargetValueStats>";
    };
    expect("bayes-stat-class-unknown",
           "NaiveBayes.html: \"a TargetValueCount whose count is zero may be omitted\" (P6.31, D71)",
           nb("i", stats("z")), {"W-BAYES-CLASS-UNKNOWN"});
    // P6.37 (B99, D83): a class is a value of the target, so a TargetValueStat
    // "-0" or "1.0" of a double target names the BayesOutput's "0" or "1"
    // (XML Schema 1.1 Part 2 §3.3.5: "0 = −0 ... equivalent for purposes of
    // enumerations"): no warning; "2" is no class and still warns.
    const auto nb_double = [](const std::string& cls) {
      return pmml(field("x", "double") + field("t", "double", "categorical"),
                  "<NaiveBayesModel functionName=\"classification\" threshold=\"0.001\">\n<MiningSchema>" + mf("x") +
                      mf("t", "usageType=\"target\"") +
                      "</MiningSchema>\n<BayesInputs><BayesInput fieldName=\"x\"><TargetValueStats>"
                      "<TargetValueStat value=\"" +
                      cls +
                      "\"><GaussianDistribution mean=\"0\" variance=\"1\"/></TargetValueStat>"
                      "<TargetValueStat value=\"1.0\"><GaussianDistribution mean=\"2\" variance=\"1\"/>"
                      "</TargetValueStat></TargetValueStats></BayesInput></BayesInputs>\n"
                      "<BayesOutput fieldName=\"t\"><TargetValueCounts><TargetValueCount value=\"0\" count=\"1\"/>"
                      "<TargetValueCount value=\"1\" count=\"1\"/></TargetValueCounts></BayesOutput>\n"
                      "</NaiveBayesModel>\n");
    };
    expect("bayes-stat-class-negative-zero",
           "XML Schema 1.1 Part 2 3.3.5: 0 = -0; NaiveBayes.html: TargetValueStats \"lists for each value Tk of the "
           "target field\" (P6.37, B99)",
           nb_double("-0"), {});
    expect("bayes-stat-class-value-unknown", "NaiveBayes.html: a class of no BayesOutput count (P6.31, D71)",
           nb_double("2"), {"W-BAYES-CLASS-UNKNOWN"});
    expect("bayes-stat-class-blanks", "P6.28: a class read without its trailing blanks is the BayesOutput's",
           nb("i", "<TargetValueStats><TargetValueStat value=\"a \"><PoissonDistribution mean=\"2\"/>"
                   "</TargetValueStat></TargetValueStats>"),
           {"W-CATEGORY-TRAILING-BLANKS"});
  }
  {
    // Design item P6.33 (B80): a KNN training cell is read through its
    // MiningField, so an empty cell (D54), a missing marker and a malformed
    // cell under asMissing or asValue are no E-VALUE-MALFORMED; a malformed
    // cell under the default returnInvalid still is. Any other cell is read
    // as document text, so its warnings stay: an integer "9.0" under asValue
    // is W-TEXT-WIDENED, a categorical string "b " under asMissing
    // W-CATEGORY-TRAILING-BLANKS (decision 8d).
    const auto knn_of = [](const std::string& type, const std::string& optype, const std::string& content,
                           const std::string& attrs, const std::string& cell) {
      return pmml(field("x", type, optype, content) + field("y", "double"),
                  "<NearestNeighborModel functionName=\"regression\" numberOfNeighbors=\"1\">\n<MiningSchema>" +
                      mf("x", attrs) + mf("y", "usageType=\"target\"") +
                      "</MiningSchema>\n<TrainingInstances><InstanceFields><InstanceField field=\"x\" column=\"x\"/>"
                      "<InstanceField field=\"y\" column=\"y\"/></InstanceFields><InlineTable><row>" +
                      cell +
                      "<y>1</y></row></InlineTable></TrainingInstances>\n<ComparisonMeasure "
                      "kind=\"distance\"><euclidean/></ComparisonMeasure>\n<KNNInputs><KNNInput "
                      "field=\"x\"/></KNNInputs>\n</NearestNeighborModel>\n");
    };
    const auto knn = [&](const std::string& marker, const std::string& attrs, const std::string& cell) {
      return knn_of("double", "continuous", marker, attrs, cell);
    };
    const std::string rule = "MiningSchema.html: \"All data entering a model must pass through the MiningSchema\" (P6.33)";
    expect("knn-cell-malformed", rule, knn("", "", "<x>abc</x>"), {"E-VALUE-MALFORMED"});
    expect("knn-cell-malformed-asvalue", rule,
           knn("", "invalidValueTreatment=\"asValue\" invalidValueReplacement=\"9\"", "<x>abc</x>"), {});
    expect("knn-cell-empty", rule + ", D54", knn("", "", "<x></x>"), {});
    expect("knn-cell-marker", rule, knn("<Value value=\"NA\" property=\"missing\"/>", "", "<x>NA</x>"), {});
    expect("knn-cell-widened-asvalue", rule + ", §3.4 rule 2",
           knn_of("integer", "continuous", "", "invalidValueTreatment=\"asValue\" invalidValueReplacement=\"9\"",
                  "<x>9.0</x>"),
           {"W-TEXT-WIDENED"});
    expect("knn-cell-blanks-asmissing", rule + ", decision 8d",
           knn_of("string", "categorical", "<Value value=\"a\"/><Value value=\"b\"/>",
                  "invalidValueTreatment=\"asMissing\"", "<x>b </x>"),
           {"W-CATEGORY-TRAILING-BLANKS"});
    // The target's cells go through the target's MiningField too (B89): an
    // empty cell and a marker are missing, a malformed one under asValue is
    // replaced; a malformed one under returnInvalid fails every record (D74)
    // and stays E-VALUE-MALFORMED. A column the engine reads through no
    // MiningField (a field that is no KNNInput, on the direct path) is
    // judged as before.
    const auto knn_y = [](const std::string& marker, const std::string& attrs, const std::string& cell,
                          const std::string& extra = "") {
      return pmml(field("x", "double") + field("y", "double", "continuous", marker) + field("s", "double"),
                  "<NearestNeighborModel functionName=\"regression\" numberOfNeighbors=\"1\">\n<MiningSchema>" +
                      mf("x") + mf("s", "usageType=\"supplementary\"") + mf("y", "usageType=\"target\" " + attrs) +
                      "</MiningSchema>\n<TrainingInstances><InstanceFields><InstanceField field=\"x\" column=\"x\"/>"
                      "<InstanceField field=\"s\" column=\"s\"/><InstanceField field=\"y\" column=\"y\"/>"
                      "</InstanceFields><InlineTable><row><x>1</x>" +
                      extra + cell +
                      "</row></InlineTable></TrainingInstances>\n<ComparisonMeasure "
                      "kind=\"distance\"><euclidean/></ComparisonMeasure>\n<KNNInputs><KNNInput "
                      "field=\"x\"/></KNNInputs>\n</NearestNeighborModel>\n");
    };
    expect("knn-target-malformed", rule + ", D74", knn_y("", "", "<y>abc</y>"), {"E-VALUE-MALFORMED"});
    expect("knn-target-malformed-asvalue", rule,
           knn_y("", "invalidValueTreatment=\"asValue\" invalidValueReplacement=\"9\"", "<y>abc</y>"), {});
    expect("knn-target-empty", rule + ", D54", knn_y("", "", "<y></y>"), {});
    expect("knn-target-marker", rule, knn_y("<Value value=\"NA\" property=\"missing\"/>", "", "<y>NA</y>"), {});
    expect("knn-cell-unread", rule, knn_y("", "", "<y>1</y>", "<s></s>"), {"E-VALUE-MALFORMED"});
  }
  expect("set-nan", "§2.7, D26: a NaN key matches nothing",
         pmml(kNum, tree(kTree,
                         "<SimpleSetPredicate field=\"x\" booleanOperator=\"isIn\"><Array type=\"real\">1 "
                         "NaN</Array></SimpleSetPredicate>")),
         {"E-KEY-NAN"});
  expect("compound-arity", "pmml-4-4.xsd: CompoundPredicate PREDICATE minOccurs=\"2\"",
         pmml(kNum, tree(kTree, "<CompoundPredicate booleanOperator=\"and\"><True/></CompoundPredicate>")),
         {"E-REQUIRED"});

  // ---- MapValues, Discretize, Norm*
  const auto mapvalues = [](const std::string& f, const std::string& rows, const std::string& type = "") {
    return "<MapValues outputColumn=\"out\"" + (type.empty() ? "" : " dataType=\"" + type + "\"") +
           "><FieldColumnPair field=\"" + f + "\" column=\"in\"/><InlineTable>" + rows + "</InlineTable></MapValues>";
  };
  const auto row = [](const std::string& in, const std::string& out) {
    return "<row><in>" + in + "</in><out>" + out + "</out></row>";
  };
  expect("mapvalues-duplicate-typed",
         "Transformations.html: \"it is an error if the table entries ... are not unique\" (B42)",
         in_model(derived("u", "string", mapvalues("i", row("1", "a") + row("1.0", "b")), "categorical")),
         {"W-TEXT-WIDENED", "E-KEY-DUPLICATE"});
  expect("mapvalues-duplicate-string", "Transformations.html: table entries unique (B42)",
         in_model(derived("u", "string", mapvalues("s", row("a", "a") + row("a", "b")), "categorical")),
         {"E-KEY-DUPLICATE"});
  expect("mapvalues-nan", "§2.7, D26: a NaN key is a load error",
         in_model(derived("u", "string", mapvalues("x", row("NaN", "a")), "categorical")), {"E-KEY-NAN"});
  expect("mapvalues-own-type", "§3.4: output cells \"as the MapValues type\" (B11)",
         in_model(derived("u", "string", mapvalues("s", row("a", "1.50")), "categorical") +
                  derived("v", "double", mapvalues("s", row("a", "abc"), "double"))),
         {"E-VALUE-MALFORMED"});
  expect("discretize-binvalue", "§3.4: binValue parsed as the Discretize type",
         in_model(derived("u", "double",
                          "<Discretize field=\"x\"><DiscretizeBin binValue=\"low\"><Interval "
                          "closure=\"openOpen\" rightMargin=\"1\"/></DiscretizeBin></Discretize>")),
         {"E-VALUE-MALFORMED"});
  expect("discretize-string-field", "Transformations.html: \"Discretization of numerical input fields\"",
         in_model(derived("u", "string",
                          "<Discretize field=\"s\"><DiscretizeBin binValue=\"low\"><Interval "
                          "closure=\"openOpen\" rightMargin=\"1\"/></DiscretizeBin></Discretize>",
                          "categorical")),
         {"E-TYPE-PARAM"});
  // D21 by position (design commit P2.8b1, typing.h untyped_value_type): an
  // untyped Discretize or MapValues has the type that applies to its place.
  const auto bins = [](const std::string& a, const std::string& b, const std::string& type = "") {
    return "<Discretize field=\"x\"" + (type.empty() ? "" : " dataType=\"" + type + "\"") + "><DiscretizeBin binValue=\"" +
           a + "\"><Interval closure=\"openOpen\" rightMargin=\"3\"/></DiscretizeBin><DiscretizeBin binValue=\"" + b +
           "\"><Interval closure=\"closedOpen\" leftMargin=\"3\"/></DiscretizeBin></Discretize>";
  };
  expect("untyped-under-fixed-result",
         "D21: under lessThan (no parameter dataType, boolean result) the values infer as Constants "
         "(Transformations.html: \"it will be inferred by the content of the element\")",
         in_model(derived("u", "boolean", call("lessThan", bins("1", "2") + constant("2")), "categorical") +
                  derived("v", "boolean", call("equal", mapvalues("s", row("a", "1") + row("b", "2.5")) + constant("1")),
                          "categorical")),
         {});
  expect("untyped-under-fixed-result-string",
         "D21: inferred texts take the least restrictive type (Functions.html: \"string double float integer\"); "
         "a string ordered against a number is E-TYPE-ORDER-MIXED (§2.7)",
         in_model(derived("u", "boolean", call("lessThan", mapvalues("s", row("a", "1") + row("b", "x")) + constant("5")),
                          "categorical")),
         {"E-TYPE-ORDER-MIXED"});
  expect("untyped-no-values",
         "D21: in a boolean field an element with no value has no text that is not boolean text, so it keeps "
         "P2.2's boolean reading (typing.h reads_every_value), and boolean does not order against a string (Q7)",
         in_model(derived("u", "boolean", call("lessThan", "<Discretize field=\"x\"/>" + constant("abc")),
                          "categorical")),
         {"E-TYPE-BOOLEAN-MIXED"});
  expect("untyped-boolean-text",
         "D21: in a boolean field an element whose every value is boolean text (XSD §3.2.2.1 \"{true, false, 1, "
         "0}\") keeps P2.2's boolean reading, so it compares with a boolean field in either order (P2.8b1 re-run: "
         "inferred as strings, equal(MapValues, b) was always false)",
         in_model(derived("u", "boolean",
                          call("equal", mapvalues("s", row("a", "true") + row("b", "false")) + ref("b")),
                          "categorical") +
                  derived("v", "boolean",
                          call("notEqual", ref("b") + mapvalues("s", row("a", " true ") + row("b", "0"))),
                          "categorical") +
                  derived("w", "boolean", call("equal", bins("true", "false") + ref("b")), "categorical")),
         {});
  expect("untyped-boolean-text-mixed",
         "D21: one value that is not boolean text (\"TRUE\": XSD literals are case-sensitive) makes the element's "
         "values inferred, strings here, and a string does not compare with a boolean (Q7)",
         in_model(derived("u", "boolean",
                          call("equal", mapvalues("s", row("a", "true") + row("b", "TRUE")) + ref("b")),
                          "categorical") +
                  derived("v", "boolean",
                          call("equal", mapvalues("s", row("a", "TRUE") + row("b", "true")) + ref("b")),
                          "categorical")),
         {"E-TYPE-BOOLEAN-MIXED", "E-TYPE-BOOLEAN-MIXED"});
  expect(
      "untyped-in-string-field",
      "D21: outside a boolean field an untyped parameter's element keeps the field's type (P2.8b1: base and "
      "JPMML 1.7.7 read it as a string), so lessThan against a string field orders two strings, not "
      "E-TYPE-ORDER-MIXED (E-CATEGORICAL-ORDERING for the categorical s, P6.22; u is referenced by an "
      "OutputField, so instantiated, P6.38)",
      pmml(kNum,
           regression(
               kMining,
               "<Output><OutputField name=\"ou\" dataType=\"string\" feature=\"transformedValue\">" + ref("u") +
                   "</OutputField></Output>" +
                   lt(derived("u", "string",
                              call("if", call("lessThan", mapvalues("s", row("a", "1") + row("b", "01")) + ref("s")) +
                                             constant("y") + constant("n")),
                              "categorical") +
                      derived("v", "string", call("concat", mapvalues("s", row("a", "01")) + constant("x")),
                              "categorical")))),
      {"E-CATEGORICAL-ORDERING"});
  expect("untyped-in-string-field-unreferenced",
         "P6.38 (13v): a LocalTransformations DerivedField no model element references is not instantiated, so "
         "orders nothing",
         in_model(derived("u", "string",
                          call("if", call("lessThan", mapvalues("s", row("a", "1") + row("b", "01")) + ref("s")) +
                                         constant("y") + constant("n")),
                          "categorical")),
         {});
  expect("untyped-typed-parameter",
         "D21: the parameter's dataType (BuiltinFunctions.html stringLength: <ParameterField dataType=\"string\"/>)",
         in_model(derived("u", "integer", call("stringLength", mapvalues("s", row("a", "abc"))))), {});
  expect("untyped-param-unreadable",
         "D21: a parameter's type applies only when it reads every value (typing.h reads_every_value); else the "
         "field's, P2.2's reading, so the values are not malformed and the argument is typed against the parameter "
         "as on base: a string condition of if (a load error since P4.3c, B53), a boolean where sin wants a number "
         "(Q7)",
         in_model(derived("u", "string",
                          call("if", mapvalues("s", row("a", "1") + row("b", "2")) + constant("y") + constant("n")),
                          "categorical") +
                  derived("v", "boolean", call("sin", mapvalues("s", row("a", "true") + row("b", "false"))),
                          "categorical")),
         {"E-TYPE-BOOLEAN-MIXED", "E-TYPE-BOOLEAN-MIXED", "W-CAST-NARROWING"});
  expect("untyped-through-arithmetic",
         "D21: + inherits its arguments' types (Functions.html), so the field's integer applies through it",
         in_model(derived("u", "integer", call("/", mapvalues("s", row("a", "1.5")) + constant("2"))) +
                  derived("v", "boolean", call("lessThan", call("+", bins("1", "2") + constant("1")) + constant("5")),
                          "categorical")),
         {"E-VALUE-MALFORMED"});
  expect("own-type-under-apply", "§3.4: an element's own dataType wins; its values are not the enclosing field's",
         in_model(derived("u", "boolean", call("lessThan", bins("1", "2", "integer") + constant("2")), "categorical") +
                  derived("v", "boolean",
                          call("lessThan", mapvalues("s", row("a", "1") + row("b", "20"), "integer") + constant("5")),
                          "categorical")),
         {});
  expect("normcontinuous-order",
         "Transformations.html: \"LinearNorm must be strictly sorted by ascending value of orig\"",
         in_model(derived("u", "double",
                          "<NormContinuous field=\"x\"><LinearNorm orig=\"1\" norm=\"0\"/><LinearNorm "
                          "orig=\"1\" norm=\"1\"/></NormContinuous>")),
         {"E-NORM-ORDER"});
  expect("normcontinuous-two", "Transformations.html: \"The sequence must contain at least two elements\"",
         in_model(derived("u", "double",
                          "<NormContinuous field=\"x\"><LinearNorm orig=\"1\" norm=\"0\"/></NormContinuous>")),
         {"E-REQUIRED"});
  expect("number-attribute", "pmml-4-4.xsd: LinearNorm@orig is NUMBER (xs:double)",
         in_model(derived("u", "double",
                          "<NormContinuous field=\"x\"><LinearNorm orig=\"1x\" norm=\"0\"/><LinearNorm "
                          "orig=\"2\" norm=\"1\"/></NormContinuous>")),
         {"E-ATTRIBUTE-MALFORMED"});
  expect("normdiscrete-integer", "Transformations.html NormDiscrete: v is a value of f (B10)",
         in_model(derived("u", "double", "<NormDiscrete field=\"i\" value=\"3\"/>")), {});

  // ---- MiningField
  expect("replacement-widens", "§3.4 / N3: a non-integer replacement widens the integer slot (D22)",
         pmml(kNum, regression(mf("x") + mf("i", "missingValueReplacement=\"2.5\"") + mf("y", "usageType=\"target\""))),
         {"W-SLOT-WIDENED"});
  expect("replacement-malformed", "§3.4 rule 3",
         pmml(kNum, regression(mf("x") + mf("i", "missingValueReplacement=\"abc\"") + mf("y", "usageType=\"target\""))),
         {"E-VALUE-MALFORMED"});
  expect("asvalue-needs-replacement", "MiningSchema.html: invalidValueReplacement \"must be present in this case\"",
         pmml(kNum, regression(mf("x", "invalidValueTreatment=\"asValue\"") + mf("y", "usageType=\"target\""))),
         {"E-REQUIRED"});
  // P6.26 (B31).
  expect("outliers-need-a-bound", "MiningSchema.html: \"At least one of those values is required\"",
         pmml(kNum, regression(mf("x", "outliers=\"asExtremeValues\"") + mf("y", "usageType=\"target\""))),
         {"E-REQUIRED"});
  expect("outliers-missing-need-a-bound", "MiningSchema.html: \"At least one of those values is required\"",
         pmml(kNum, regression(mf("x", "outliers=\"asMissingValues\"") + mf("y", "usageType=\"target\""))),
         {"E-REQUIRED"});
  expect("outliers-one-bound", "MiningSchema.html: lowValue, highValue: \"At least one of those values\"",
         pmml(kNum, regression(mf("x", "outliers=\"asExtremeValues\" highValue=\"3\"") + mf("y"))), {});
  expect("outliers-asis-no-bound", "MiningSchema.html: asIs \"field values treated at face value\"",
         pmml(kNum, regression(mf("x", "outliers=\"asIs\"") + mf("y", "usageType=\"target\""))), {});
  // P6.26 (B81, D67): "Outliers are valid numeric values".
  expect("outliers-string", "MiningSchema.html: \"Outliers are valid numeric values\"",
         pmml(kNum, regression(mf("s", "outliers=\"asExtremeValues\" lowValue=\"5\"") + mf("y", "usageType=\"target\""))),
         {"W-OUTLIERS-NOT-NUMERIC"});
  expect("outliers-boolean", "MiningSchema.html: \"Outliers are valid numeric values\"",
         pmml(kNum, regression(mf("b", "outliers=\"asMissingValues\" lowValue=\"0\" highValue=\"0.5\"") +
                               mf("y", "usageType=\"target\""))),
         {"W-OUTLIERS-NOT-NUMERIC"});
  expect("outliers-string-asis", "MiningSchema.html: asIs \"field values treated at face value\"",
         pmml(kNum, regression(mf("s", "outliers=\"asIs\" lowValue=\"5\"") + mf("y", "usageType=\"target\""))), {});

  // P6.42 (D90): the Target of the prediction is the target field's (or the
  // one without field); any other is W-TARGET-IGNORED. Targets.html: min,
  // max, rescaleFactor, rescaleConstant and castInteger transform "the
  // predicted value". A Target never makes another field the model's target:
  // the Node scores "a" stay classes of c, not values of the double x.
  const std::string tg_rule = "Targets.html: the Target transforms \"the predicted value\" (P6.42, D90)";
  expect("target-other-field", tg_rule,
         pmml(kNum, regression(kMining, "<Targets><Target field=\"x\" rescaleFactor=\"2\"/><Target field=\"y\"/></Targets>\n")),
         {"W-TARGET-IGNORED"});
  expect("target-other-field-only", tg_rule,
         pmml(kNum, regression(kMining, "<Targets><Target field=\"x\" rescaleFactor=\"2\"/></Targets>\n")),
         {"W-TARGET-IGNORED"});
  expect("target-of-target", tg_rule,
         pmml(kNum, regression(kMining, "<Targets><Target field=\"y\" rescaleFactor=\"2\"/></Targets>\n")), {});
  expect("target-without-field", tg_rule,
         pmml(kNum, regression(kMining, "<Targets><Target rescaleFactor=\"2\"/></Targets>\n")), {});
  expect("target-other-field-first-classes", tg_rule,
         pmml(kNum, tree(kTree, "<True/>", "<Targets><Target field=\"x\"/><Target field=\"c\"/></Targets>\n")),
         {"W-TARGET-IGNORED"});
  // Two target MiningFields: the model's target is the first in document
  // order, as the engine's (MiningSchema::get_target), so the warning names
  // the Target the engine drops (JPMML 1.7.7 refuses such a model).
  const std::string two_targets = mf("x") + mf("y", "usageType=\"target\"") + mf("i", "usageType=\"target\"");
  const std::string two_targets_i_first = mf("x") + mf("i", "usageType=\"target\"") + mf("y", "usageType=\"target\"");
  expect("target-two-targets-first", tg_rule,
         pmml(kNum, regression(two_targets, "<Targets><Target field=\"y\" rescaleFactor=\"2\"/></Targets>\n")), {});
  expect("target-two-targets-second", tg_rule,
         pmml(kNum, regression(two_targets, "<Targets><Target field=\"i\" rescaleFactor=\"2\"/></Targets>\n")),
         {"W-TARGET-IGNORED"});
  expect("target-two-targets-reversed", tg_rule,
         pmml(kNum, regression(two_targets_i_first, "<Targets><Target field=\"y\" rescaleFactor=\"2\"/></Targets>\n")),
         {"W-TARGET-IGNORED"});
  // The Target without field first, then the first target's: the first
  // applies (16b), the other is ignored; it loads (P6.40's check does not
  // count a Target without field when there are two target MiningFields,
  // As built (P6.42) choice (f)).
  expect("target-two-targets-without-field", tg_rule,
         pmml(kNum, regression(two_targets, "<Targets><Target rescaleConstant=\"1\"/><Target field=\"y\"/></Targets>\n")),
         {"W-TARGET-IGNORED"});
  // No target MiningField: the Target without field, else the one Target of
  // a field the MiningSchema does not list (MiningSchema.html: "The
  // definition of target fields in the MiningSchema is not required").
  const std::string no_target = mf("x") + mf("i");
  expect("target-undeclared", tg_rule,
         pmml(kNum, regression(no_target, "<Targets><Target field=\"y\" rescaleFactor=\"2\"/></Targets>\n")),
         {"W-SCOPE-IMPLICIT"});
  expect("target-undeclared-input", tg_rule,
         pmml(kNum, regression(no_target, "<Targets><Target field=\"x\" rescaleFactor=\"2\"/></Targets>\n")),
         {"W-TARGET-IGNORED"});
  expect("target-undeclared-two", tg_rule,
         pmml(kNum, regression(no_target, "<Targets><Target field=\"y\"/><Target field=\"s\"/></Targets>\n")),
         {"W-SCOPE-IMPLICIT", "W-SCOPE-IMPLICIT", "W-TARGET-IGNORED", "W-TARGET-IGNORED"});
  expect("target-undeclared-and-without-field", tg_rule,
         pmml(kNum, regression(no_target, "<Targets><Target field=\"y\"/><Target rescaleFactor=\"2\"/></Targets>\n")),
         {"W-SCOPE-IMPLICIT", "W-TARGET-IGNORED"});

  // Design item P6.60 (decision (25)): an applied Target whose TargetValues
  // name one class twice is the engine's load error E-KEY-DUPLICATE (its
  // Target constructor, core/target.h), and the report shows it, by the
  // engine's rule (bind::target_classes_twice): the same text twice, two
  // texts that read as one without their trailing blanks (DataDictionary.html:
  // "Trailing blanks in categorical input values are not significant",
  // decision (g); P6.28, D69), two texts of one value of a non-string target
  // ("1" and "1.0", §3.4 K1; "-0" and "0", (12u); NaN twice, (7a); P6.39,
  // D84). Targets.html: "The attribute priorProbability specifies a default
  // probability for the corresponding target category". A Target the model
  // does not apply (W-TARGET-IGNORED) is not built, and keeps that warning
  // alone.
  {
    const std::string rule = "Targets.html: priorProbability \"specifies a default probability for the "
                             "corresponding target category\" (P6.39, D84; P6.60, decision (25))";
    const auto tv = [](const std::string& value, const std::string& extra = "priorProbability=\"0.5\"") {
      return "<TargetValue" + (value.empty() ? std::string() : " value=\"" + value + "\"") + " " + extra + "/>";
    };
    const auto c_target = [&](const std::string& values, const std::string& field = " field=\"c\"") {
      return tree(kTree, "<True/>", "<Targets><Target" + field + ">" + values + "</Target></Targets>\n");
    };
    const auto y_target = [&](const std::string& values, const std::string& dictionary = kNum) {
      return pmml(dictionary, regression(kMining, "<Targets><Target field=\"y\">" + values + "</Target></Targets>\n"));
    };
    expect("target-class-twice-same-text", rule, pmml(kNum, c_target(tv("a") + tv("a"))), {"E-KEY-DUPLICATE"});
    expect("target-class-twice-without-field", rule, pmml(kNum, c_target(tv("a") + tv("a"), "")),
           {"E-KEY-DUPLICATE"});
    expect("target-class-twice-merged-blanks", rule, pmml(kNum, c_target(tv("a") + tv("b") + tv("a "))),
           {"W-CATEGORY-TRAILING-BLANKS", "E-KEY-DUPLICATE"});
    // The target's own Values "a" and "a " keep two classes (P6.6b distinct
    // guard), so the TargetValues "a" and "a " do not merge.
    expect("target-class-blanks-kept-by-values", rule,
           pmml(kNum + field("k", "string", "categorical", "<Value value=\"a\"/><Value value=\"a \"/>"),
                "<TreeModel functionName=\"classification\"><MiningSchema>" + mf("x") +
                    mf("k", "usageType=\"target\"") + "</MiningSchema><Targets><Target field=\"k\">" + tv("a") +
                    tv("a ") + "</Target></Targets><Node score=\"a\"><True/></Node></TreeModel>\n"),
           {"W-CATEGORY-TRAILING-BLANKS", "W-CATEGORY-TRAILING-BLANKS"});
    expect("target-class-string-numeric-texts", rule, pmml(kNum, c_target(tv("1") + tv("1.0"))), {});
    expect("target-class-twice-k1", rule, y_target(tv("1") + tv("1.0")), {"E-KEY-DUPLICATE"});
    expect("target-class-twice-zero", rule, y_target(tv("-0") + tv("0")), {"E-KEY-DUPLICATE"});
    expect("target-class-twice-nan", rule, y_target(tv("NaN") + tv("NaN")), {"E-KEY-DUPLICATE"});
    expect("target-class-twice-float", rule,
           y_target(tv("1") + tv("1.00000001"), field("x", "double") + field("i", "integer") +
                                                     field("s", "string", "categorical") +
                                                     field("b", "boolean", "categorical") + field("y", "float")),
           {"E-KEY-DUPLICATE"});
    expect("target-class-distinct-double", rule, y_target(tv("1") + tv("1.5")), {});
    // TargetValues without a value name no class.
    expect("target-defaults-without-value", rule,
           y_target(tv("", "defaultValue=\"1\"") + tv("", "defaultValue=\"2\"")), {});
    expect("target-class-twice-ignored", rule,
           pmml(kNum, regression(kMining, "<Targets><Target field=\"x\">" + tv("1") + tv("1.0") +
                                              "</Target></Targets>\n")),
           {"W-TARGET-IGNORED"});
    expect("target-class-twice-ignored-second", rule,
           pmml(kNum, regression(kMining, "<Targets><Target field=\"y\">" + tv("1") + "</Target><Target field=\"x\">" +
                                              tv("1") + tv("1.0") + "</Target></Targets>\n")),
           {"W-TARGET-IGNORED"});
    // A TimeSeriesModel, an AnomalyDetectionModel and a TextModel never read
    // their Targets (the engine builds no Target for them: they are no
    // InternalModel), so they load with a class listed twice and the report
    // shows nothing for it; an AnomalyDetectionModel's inner model is an
    // InternalModel, and its Target is checked.
    const std::string twice = "<Targets><Target field=\"t\">" + tv("1") + tv("1") + "</Target></Targets>\n";
    expect("target-class-twice-timeseries", rule,
           pmml(field("t", "double"),
                "<TimeSeriesModel functionName=\"timeSeries\" bestFit=\"ARIMA\"><MiningSchema>" +
                    mf("t", "usageType=\"target\"") + "</MiningSchema>" + twice +
                    "<TimeSeries usage=\"original\"><TimeValue index=\"0\" value=\"20.0\"/></TimeSeries>"
                    "<ARIMA constantTerm=\"0\" predictionMethod=\"conditionalLeastSquares\"><NonseasonalComponent "
                    "p=\"1\" d=\"0\" q=\"0\"><AR><Array n=\"1\" type=\"real\">0.5</Array></AR></NonseasonalComponent>"
                    "</ARIMA></TimeSeriesModel>\n"),
           {});
    const auto anomaly = [&](const std::string& outer, const std::string& inner) {
      return pmml(field("x", "double") + field("t", "double"),
                  "<AnomalyDetectionModel algorithmType=\"iforest\" sampleDataSize=\"3\" functionName=\"regression\">"
                  "<MiningSchema>" +
                      mf("x") + mf("t", "usageType=\"predicted\"") + "</MiningSchema>" + outer +
                      "<TreeModel functionName=\"regression\"><MiningSchema>" + mf("x") +
                      mf("t", "usageType=\"predicted\"") + "</MiningSchema>" + inner +
                      "<Node score=\"1\"><True/></Node></TreeModel></AnomalyDetectionModel>\n");
    };
    expect("target-class-twice-anomaly", rule, anomaly(twice, ""), {});
    expect("target-class-twice-anomaly-inner", rule, anomaly("", twice), {"E-KEY-DUPLICATE"});
    expect("target-class-twice-text", rule,
           pmml(field("r", "string", "categorical") +
                    field("t", "string", "categorical", "<Value value=\"p\"/><Value value=\"n\"/>"),
                "<TextModel functionName=\"classification\" numberOfTerms=\"2\" numberOfDocuments=\"2\"><MiningSchema>" +
                    mf("r") + mf("t", "usageType=\"predicted\"") + "</MiningSchema>" + twice +
                    "<TextDictionary><Array n=\"2\" type=\"string\">good bad</Array></TextDictionary><TextCorpus>"
                    "<TextDocument id=\"1\" name=\"p\"/><TextDocument id=\"2\" name=\"n\"/></TextCorpus>"
                    "<DocumentTermMatrix><Matrix nbRows=\"2\" nbCols=\"2\"><MatCell row=\"1\" col=\"1\">1.0</MatCell>"
                    "<MatCell row=\"2\" col=\"2\">1.0</MatCell></Matrix></DocumentTermMatrix>"
                    "<TextModelNormalization localTermWeights=\"termFrequency\" documentNormalization=\"cosine\"/>"
                    "<TextModelSimiliarity similarityType=\"cosine\"/><ClassLabels><Array n=\"2\" type=\"string\">p n"
                    "</Array></ClassLabels></TextModel>\n"),
           {"U-ELEMENT"});  // ClassLabels: no binder rule yet
    // The engine's message, at the later TargetValue's line.
    for (const auto& [doc, text, line] :
         std::vector<std::tuple<std::string, std::string, std::uint32_t>>{
             {pmml(kNum, c_target(tv("a") + "\n" + tv("b") + "\n" + tv("a"))),
              "Targets: Target \"c\" TargetValues 1 and 3 name class \"a\" twice (Targets.html: \"The attribute "
              "priorProbability specifies a default probability for the corresponding target category\"; one entry "
              "per class: P6.39, D84)",
              16},
             {y_target(tv("4") + "\n" + tv("4.0")),
              "Targets: Target \"y\" TargetValues 1 and 2 name class \"4\" twice (written \"4\" and \"4.0\")", 15},
             {pmml(kNum, c_target(tv("a") + "\n" + tv("a "))),
              "TargetValue \"a \" and \"a\" of the TargetValues of a Target are one class of the categorical string "
              "target once read without their trailing blanks",
              15}}) {
      const Binder b(doc);
      bool found = false;
      for (const Diagnostic& d : b.diagnostics().all())
        if (d.code == "E-KEY-DUPLICATE" && d.line == line && d.message.find(text) != std::string::npos) found = true;
      check(found, "target-class-twice-message", rule + "\n    want line " + std::to_string(line) + ": " + text + "\n" +
                                                     dump(b));
    }
  }

  // Design item P6.61 (decision (26)): every duplicate-entry load error the
  // engine raises while reading a model is in the report, with the engine's
  // message at the later entry, by the engine's own rule (binder.h, after
  // target_field_names): two Targets of one field (P6.40, B110), the
  // RegressionTables, a Node's ScoreDistributions, a NeuralNetwork's
  // NeuralOutputs and the TargetValueCounts and TargetValueStats of a
  // NaiveBayesModel naming one class or two texts read as one (P6.28, D69;
  // P6.39, D84; P6.34, P6.31), the CategoricalPredictors of one name and
  // value and the PairCounts of one value (P6.40, D88; P6.34, D82), the
  // PCells of one location (P6.37, P6.39), the SVM machines' classes (P6.40,
  // D87), Items and Itemsets of one id (P6.51, B123). Each message below is
  // the engine's load error for the same document (cpmml::Model; the
  // P6.61 probes), and each near miss loads in the engine.
  {
    const std::string rule = "decision (26): the engine's duplicate-entry load errors in the report (P6.61)";
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="y" optype="continuous" dataType="double"></DataField>
)P", R"P(<RegressionModel functionName="regression"><MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>
<Targets>
<Target field="y" rescaleFactor="2"/>
<Target field="y"/>
</Targets>
<RegressionTable intercept="1"/></RegressionModel>
)P");
      expect("engine-entry-tg-same-field", rule, doc, {"E-KEY-DUPLICATE", "W-TARGET-IGNORED"});
      engine_message("engine-entry-tg-same-field", doc, 11,
                     "Targets: Targets 1 and 2 name field \"y\" twice (Targets.html: \"The same field can have different target specifications in different models\"; one Target per field: P6.40)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="y" optype="continuous" dataType="double"></DataField>
)P", R"P(<RegressionModel functionName="regression"><MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>
<Targets>
<Target rescaleFactor="2"/>
<Target field="y"/>
</Targets>
<RegressionTable intercept="1"/></RegressionModel>
)P");
      expect("engine-entry-tg-nofield-and-field", rule, doc, {"E-KEY-DUPLICATE", "W-TARGET-IGNORED"});
      engine_message("engine-entry-tg-nofield-and-field", doc, 11,
                     "Targets: Targets 1 and 2 name field \"y\" twice (Targets.html: \"The same field can have different target specifications in different models\"; one Target per field: P6.40)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="y" optype="continuous" dataType="double"></DataField>
)P", R"P(<RegressionModel functionName="regression"><MiningSchema><MiningField name="x"/></MiningSchema>
<Targets>
<Target rescaleFactor="2"/>
<Target rescaleFactor="3"/>
</Targets>
<RegressionTable intercept="1"/></RegressionModel>
)P");
      expect("engine-entry-tg-two-nofield-no-target", rule, doc, {"E-KEY-DUPLICATE"});
      engine_message("engine-entry-tg-two-nofield-no-target", doc, 11,
                     "Targets: Targets 1 and 2 name field \"\" twice (Targets.html: \"The same field can have different target specifications in different models\"; one Target per field: P6.40)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="y" optype="continuous" dataType="double"></DataField>
)P", R"P(<RegressionModel functionName="regression"><MiningSchema><MiningField name="x" usageType="target"/><MiningField name="y" usageType="target"/></MiningSchema>
<Targets>
<Target field="x"/>
<Target field="x"/>
</Targets>
<RegressionTable intercept="1"/></RegressionModel>
)P");
      expect("engine-entry-tg-two-targets-x-twice", rule, doc, {"E-KEY-DUPLICATE", "W-TARGET-IGNORED"});
      engine_message("engine-entry-tg-two-targets-x-twice", doc, 11,
                     "Targets: Targets 1 and 2 name field \"x\" twice (Targets.html: \"The same field can have different target specifications in different models\"; one Target per field: P6.40)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="y" optype="continuous" dataType="double"></DataField>
)P", R"P(<RegressionModel functionName="regression"><MiningSchema><MiningField name="x"/><MiningField name="y" usageType="target"/></MiningSchema>
<Targets>
<Target field="y"/>
<Target field="x"/>
</Targets>
<RegressionTable intercept="1"/></RegressionModel>
)P");
      expect("engine-entry-tg-other-field-ok", rule, doc, {"W-TARGET-IGNORED"});
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="y" optype="continuous" dataType="double"></DataField>
)P", R"P(<RegressionModel functionName="regression"><MiningSchema><MiningField name="x" usageType="target"/><MiningField name="y" usageType="target"/></MiningSchema>
<Targets>
<Target/>
<Target field="y"/>
</Targets>
<RegressionTable intercept="1"/></RegressionModel>
)P");
      expect("engine-entry-tg-two-targets-nofield-ok", rule, doc, {"W-TARGET-IGNORED"});
    }
    {
      const std::string doc = pmml(R"P(<DataField name="t" optype="continuous" dataType="double"></DataField>
)P", R"P(<TimeSeriesModel functionName="timeSeries" bestFit="ARIMA"><MiningSchema><MiningField name="t" usageType="target"/></MiningSchema><Targets><Target field="t"/>
<Target field="t"/></Targets><TimeSeries usage="original"><TimeValue index="0" value="20.0"/></TimeSeries><ARIMA constantTerm="0" predictionMethod="conditionalLeastSquares"><NonseasonalComponent p="1" d="0" q="0"><AR><Array n="1" type="real">0.5</Array></AR></NonseasonalComponent></ARIMA></TimeSeriesModel>
)P");
      expect("engine-entry-tg-timeseries-ok", rule, doc, {"W-TARGET-IGNORED"});
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="string"></DataField>
)P", R"P(<RegressionModel functionName="classification" normalizationMethod="softmax"><MiningSchema><MiningField name="x"/><MiningField name="c" usageType="target"/></MiningSchema>
<RegressionTable intercept="0" targetCategory="a"/>
<RegressionTable intercept="1" targetCategory="b"/>
<RegressionTable intercept="2" targetCategory="a"/>
</RegressionModel>
)P");
      expect("engine-entry-rt-same", rule, doc, {"E-KEY-DUPLICATE"});
      engine_message("engine-entry-rt-same", doc, 11,
                     "RegressionModel: RegressionTables 1 and 3 name class \"a\" twice (Regression.html: \"If the model is used to predict a categorical field, then there are two or more RegressionTables and each one must have the attribute targetCategory defined with a unique value\"; \"These models should contain exactly one regression table for each targetCategory\"; one entry per class: P6.39, D84)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="string"></DataField>
)P", R"P(<RegressionModel functionName="classification" normalizationMethod="softmax"><MiningSchema><MiningField name="x"/><MiningField name="c" usageType="target"/></MiningSchema>
<RegressionTable intercept="0" targetCategory="a"/>
<RegressionTable intercept="1" targetCategory="b"/>
<RegressionTable intercept="2" targetCategory="a "/>
</RegressionModel>
)P");
      expect("engine-entry-rt-merged", rule, doc, {"E-KEY-DUPLICATE", "W-CATEGORY-TRAILING-BLANKS"});
      engine_message("engine-entry-rt-merged", doc, 11,
                     "RegressionTable \"a \" and \"a\" of the RegressionTables are one class of the categorical string target once read without their trailing blanks (DataDictionary.html: \"Trailing blanks in categorical input values are not significant\"; Transformations.html: \"it is an error if the table entries used for matching are not unique\"; P6.28, D69)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="integer"></DataField>
)P", R"P(<RegressionModel functionName="classification" normalizationMethod="softmax"><MiningSchema><MiningField name="x"/><MiningField name="c" usageType="target"/></MiningSchema>
<RegressionTable intercept="0" targetCategory="1"/>
<RegressionTable intercept="1" targetCategory="2"/>
<RegressionTable intercept="2" targetCategory="1.0"/>
</RegressionModel>
)P");
      expect("engine-entry-rt-int-k1", rule, doc, {"E-KEY-DUPLICATE", "W-TEXT-WIDENED"});
      engine_message("engine-entry-rt-int-k1", doc, 11,
                     "RegressionModel: RegressionTables 1 and 3 name class \"1\" twice (written \"1\" and \"1.0\") (Regression.html: \"If the model is used to predict a categorical field, then there are two or more RegressionTables and each one must have the attribute targetCategory defined with a unique value\"; \"These models should contain exactly one regression table for each targetCategory\"; one entry per class: P6.39, D84)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="double"></DataField>
)P", R"P(<RegressionModel functionName="classification" normalizationMethod="softmax"><MiningSchema><MiningField name="x"/><MiningField name="c" usageType="target"/></MiningSchema>
<RegressionTable intercept="0" targetCategory="0"/>
<RegressionTable intercept="1" targetCategory="-0"/>
</RegressionModel>
)P");
      expect("engine-entry-rt-double-zero", rule, doc, {"E-KEY-DUPLICATE"});
      engine_message("engine-entry-rt-double-zero", doc, 10,
                     "RegressionModel: RegressionTables 1 and 2 name class \"0\" twice (written \"0\" and \"-0\") (Regression.html: \"If the model is used to predict a categorical field, then there are two or more RegressionTables and each one must have the attribute targetCategory defined with a unique value\"; \"These models should contain exactly one regression table for each targetCategory\"; one entry per class: P6.39, D84)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="string"></DataField>
)P", R"P(<RegressionModel functionName="classification" normalizationMethod="softmax"><MiningSchema><MiningField name="x"/><MiningField name="c" usageType="target"/></MiningSchema>
<RegressionTable intercept="0" targetCategory="1"/>
<RegressionTable intercept="1" targetCategory="1.0"/>
</RegressionModel>
)P");
      expect("engine-entry-rt-string-k1-ok", rule, doc, {});
    }
    {
      const std::string doc = pmml(R"P(<DataField name="s" optype="categorical" dataType="string"></DataField>
<DataField name="y" optype="continuous" dataType="double"></DataField>
)P", R"P(<RegressionModel functionName="regression"><MiningSchema><MiningField name="s"/><MiningField name="y" usageType="target"/></MiningSchema>
<RegressionTable intercept="0">
<CategoricalPredictor name="s" value="a" coefficient="1"/>
<CategoricalPredictor name="s" value="b" coefficient="2"/>
<CategoricalPredictor name="s" value="a" coefficient="3"/>
</RegressionTable>
</RegressionModel>
)P");
      expect("engine-entry-cp-same", rule, doc, {"E-KEY-DUPLICATE"});
      engine_message("engine-entry-cp-same", doc, 12,
                     "RegressionModel: RegressionTable 1 CategoricalPredictors 1 and 3 of field \"s\" name value \"a\" twice (Regression.html: \"it must not have multiple CategoricalPredictors with the same pair of name and value\"; one entry per value: P6.40, D88)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="s" optype="continuous" dataType="integer"></DataField>
<DataField name="y" optype="continuous" dataType="double"></DataField>
)P", R"P(<RegressionModel functionName="regression"><MiningSchema><MiningField name="s"/><MiningField name="y" usageType="target"/></MiningSchema>
<RegressionTable intercept="0">
<CategoricalPredictor name="s" value="1" coefficient="1"/>
<CategoricalPredictor name="s" value="2" coefficient="2"/>
<CategoricalPredictor name="s" value="1.0" coefficient="3"/>
</RegressionTable>
</RegressionModel>
)P");
      expect("engine-entry-cp-int-k1", rule, doc, {"E-KEY-DUPLICATE", "W-TEXT-WIDENED"});
      engine_message("engine-entry-cp-int-k1", doc, 12,
                     "RegressionModel: RegressionTable 1 CategoricalPredictors 1 and 3 of field \"s\" name value \"1\" twice (written \"1\" and \"1.0\") (Regression.html: \"it must not have multiple CategoricalPredictors with the same pair of name and value\"; one entry per value: P6.40, D88)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="s" optype="continuous" dataType="double"></DataField>
<DataField name="y" optype="continuous" dataType="double"></DataField>
)P", R"P(<RegressionModel functionName="regression"><MiningSchema><MiningField name="s"/><MiningField name="y" usageType="target"/></MiningSchema>
<RegressionTable intercept="0">
<CategoricalPredictor name="s" value="NaN" coefficient="1"/>
<CategoricalPredictor name="s" value="1" coefficient="2"/>
<CategoricalPredictor name="s" value="NaN" coefficient="3"/>
</RegressionTable>
</RegressionModel>
)P");
      expect("engine-entry-cp-double-nan", rule, doc, {"E-KEY-DUPLICATE"});
      engine_message("engine-entry-cp-double-nan", doc, 12,
                     "RegressionModel: RegressionTable 1 CategoricalPredictors 1 and 3 of field \"s\" name value \"NaN\" twice (Regression.html: \"it must not have multiple CategoricalPredictors with the same pair of name and value\"; one entry per value: P6.40, D88)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="s" optype="categorical" dataType="boolean"></DataField>
<DataField name="y" optype="continuous" dataType="double"></DataField>
)P", R"P(<RegressionModel functionName="regression"><MiningSchema><MiningField name="s"/><MiningField name="y" usageType="target"/></MiningSchema>
<RegressionTable intercept="0">
<CategoricalPredictor name="s" value="true" coefficient="1"/>
<CategoricalPredictor name="s" value="1" coefficient="2"/>
</RegressionTable>
</RegressionModel>
)P");
      expect("engine-entry-cp-bool", rule, doc, {"E-KEY-DUPLICATE"});
      engine_message("engine-entry-cp-bool", doc, 11,
                     "RegressionModel: RegressionTable 1 CategoricalPredictors 1 and 2 of field \"s\" name value \"true\" twice (written \"true\" and \"1\") (Regression.html: \"it must not have multiple CategoricalPredictors with the same pair of name and value\"; one entry per value: P6.40, D88)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="s" optype="categorical" dataType="string"></DataField>
<DataField name="c" optype="categorical" dataType="string"></DataField>
)P", R"P(<RegressionModel functionName="classification"><MiningSchema><MiningField name="s"/><MiningField name="c" usageType="target"/></MiningSchema>
<RegressionTable intercept="0" targetCategory="a"><CategoricalPredictor name="s" value="u" coefficient="1"/></RegressionTable>
<RegressionTable intercept="0" targetCategory="b">
<CategoricalPredictor name="s" value="u" coefficient="1"/>
<CategoricalPredictor name="s" value="v" coefficient="1"/>
<CategoricalPredictor name="s" value="u" coefficient="2"/>
</RegressionTable>
</RegressionModel>
)P");
      expect("engine-entry-cp-second-table", rule, doc, {"E-KEY-DUPLICATE"});
      engine_message("engine-entry-cp-second-table", doc, 13,
                     "RegressionModel: RegressionTable 2 CategoricalPredictors 1 and 3 of field \"s\" name value \"u\" twice (Regression.html: \"it must not have multiple CategoricalPredictors with the same pair of name and value\"; one entry per value: P6.40, D88)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="s" optype="categorical" dataType="string"></DataField>
<DataField name="y" optype="continuous" dataType="double"></DataField>
)P", R"P(<RegressionModel functionName="regression"><MiningSchema><MiningField name="s"/><MiningField name="y" usageType="target"/></MiningSchema>
<RegressionTable intercept="0">
<CategoricalPredictor name="s" value="a" coefficient="1"/>
<CategoricalPredictor name="s" value="a " coefficient="2"/>
</RegressionTable>
</RegressionModel>
)P");
      expect("engine-entry-cp-blank-kept-ok", rule, doc, {"W-CATEGORY-TRAILING-BLANKS"});
    }
    {
      const std::string doc = pmml(R"P(<DataField name="s" optype="categorical" dataType="string"></DataField>
<DataField name="y" optype="continuous" dataType="double"></DataField>
)P", R"P(<RegressionModel functionName="regression"><MiningSchema><MiningField name="s"/><MiningField name="y" usageType="target"/></MiningSchema>
<RegressionTable intercept="0">
<CategoricalPredictor name="s" value="1" coefficient="1"/>
<CategoricalPredictor name="s" value="1.0" coefficient="2"/>
</RegressionTable>
</RegressionModel>
)P");
      expect("engine-entry-cp-string-k1-ok", rule, doc, {});
    }
    {
      const std::string doc = pmml(R"P(<DataField name="s" optype="continuous" dataType="integer"></DataField>
<DataField name="y" optype="continuous" dataType="double"></DataField>
)P", R"P(<RegressionModel functionName="regression"><MiningSchema><MiningField name="s"/><MiningField name="y" usageType="target"/></MiningSchema>
<RegressionTable intercept="0">
<CategoricalPredictor name="s" value="abc" coefficient="1"/>
<CategoricalPredictor name="s" value="1" coefficient="2"/>
<CategoricalPredictor name="s" value="1" coefficient="3"/>
</RegressionTable>
</RegressionModel>
)P");
      expect("engine-entry-cp-malformed-first", rule, doc, {"E-VALUE-MALFORMED"});
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="string"></DataField>
)P", R"P(<TreeModel functionName="classification"><MiningSchema><MiningField name="x"/><MiningField name="c" usageType="target"/></MiningSchema>
<Node score="a"><True/>
<Node id="n1" score="a"><True/>
<ScoreDistribution value="a" recordCount="1"/>
<ScoreDistribution value="b" recordCount="2"/>
<ScoreDistribution value="a" recordCount="3"/>
</Node>
</Node>
</TreeModel>
)P");
      expect("engine-entry-sd-same", rule, doc, {"E-KEY-DUPLICATE"});
      engine_message("engine-entry-sd-same", doc, 13,
                     "TreeModel: Node \"n1\" ScoreDistributions 1 and 3 name class \"a\" twice (TreeModel.html, ScoreDistribution: \"If the Node holds an enumeration, each entry of the enumeration is stored in one ScoreDistribution element\"; one entry per class: P6.39, D84)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="string"></DataField>
)P", R"P(<TreeModel functionName="classification"><MiningSchema><MiningField name="x"/><MiningField name="c" usageType="target"/></MiningSchema>
<Node score="a"><True/>
<Node score="a"><True/>
<ScoreDistribution value="a" recordCount="1"/>
<ScoreDistribution value="a" recordCount="2"/>
</Node>
</Node>
</TreeModel>
)P");
      expect("engine-entry-sd-same-noid", rule, doc, {"E-KEY-DUPLICATE"});
      engine_message("engine-entry-sd-same-noid", doc, 12,
                     "TreeModel: a Node's ScoreDistributions 1 and 2 name class \"a\" twice (TreeModel.html, ScoreDistribution: \"If the Node holds an enumeration, each entry of the enumeration is stored in one ScoreDistribution element\"; one entry per class: P6.39, D84)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="string"></DataField>
)P", R"P(<TreeModel functionName="classification"><MiningSchema><MiningField name="x"/><MiningField name="c" usageType="target"/></MiningSchema>
<Node score="a"><True/>
<Node id="n1" score="a"><True/>
<ScoreDistribution value="a" recordCount="1"/>
<ScoreDistribution value="a " recordCount="2"/>
</Node>
</Node>
</TreeModel>
)P");
      expect("engine-entry-sd-merged", rule, doc, {"E-KEY-DUPLICATE", "W-CATEGORY-TRAILING-BLANKS"});
      engine_message("engine-entry-sd-merged", doc, 12,
                     "ScoreDistribution \"a \" and \"a\" of the ScoreDistributions of a Node are one class of the categorical string target once read without their trailing blanks (DataDictionary.html: \"Trailing blanks in categorical input values are not significant\"; Transformations.html: \"it is an error if the table entries used for matching are not unique\"; P6.28, D69)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="continuous" dataType="double"></DataField>
)P", R"P(<TreeModel functionName="regression"><MiningSchema><MiningField name="x"/><MiningField name="c" usageType="target"/></MiningSchema>
<Node score="0"><True/>
<Node id="n1" score="0"><True/>
<ScoreDistribution value="0" recordCount="1"/>
<ScoreDistribution value="-0" recordCount="2"/>
</Node>
</Node>
</TreeModel>
)P");
      expect("engine-entry-sd-double-zero-reg", rule, doc, {"E-KEY-DUPLICATE"});
      engine_message("engine-entry-sd-double-zero-reg", doc, 12,
                     "TreeModel: Node \"n1\" ScoreDistributions 1 and 2 name class \"0\" twice (written \"0\" and \"-0\") (TreeModel.html, ScoreDistribution: \"If the Node holds an enumeration, each entry of the enumeration is stored in one ScoreDistribution element\"; one entry per class: P6.39, D84)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="string"></DataField>
)P", R"P(<TreeModel functionName="classification"><MiningSchema><MiningField name="x"/><MiningField name="c" usageType="target"/></MiningSchema>
<Node score="1"><True/>
<Node id="n1" score="1"><True/>
<ScoreDistribution value="1" recordCount="1"/>
<ScoreDistribution value="1.0" recordCount="2"/>
</Node>
</Node>
</TreeModel>
)P");
      expect("engine-entry-sd-string-k1-ok", rule, doc, {});
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x1" optype="continuous" dataType="double"></DataField>
<DataField name="label" optype="categorical" dataType="string"><Value value="A"/><Value value="B"/><Value value="C"/></DataField>
)P", R"P(<GeneralRegressionModel modelType="multinomialLogistic" functionName="classification"><MiningSchema><MiningField name="x1"/><MiningField name="label" usageType="predicted"/></MiningSchema>
<ParameterList><Parameter name="p0"/><Parameter name="p1"/></ParameterList>
<CovariateList><Predictor name="x1"/></CovariateList>
<PPMatrix><PPCell value="1" predictorName="x1" parameterName="p1"/></PPMatrix>
<ParamMatrix>
<PCell parameterName="p0" targetCategory="A" df="1" beta="0"/>
<PCell parameterName="p1" targetCategory="A" df="1" beta="1"/>
<PCell parameterName="p0" targetCategory="A" df="1" beta="2"/>
</ParamMatrix>
</GeneralRegressionModel>
)P");
      expect("engine-entry-pc-same", rule, doc, {"E-KEY-DUPLICATE"});
      engine_message("engine-entry-pc-same", doc, 15,
                     "GeneralRegressionModel: PCells of parameter \"p0\" name class \"A\" twice (GeneralRegression.html, PCell: \"The optional targetCategory and required parameterName attributes determine the cell's location in the Parameter matrix\"; one entry per class: P6.39, D84)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x1" optype="continuous" dataType="double"></DataField>
<DataField name="label" optype="categorical" dataType="string"><Value value="A"/><Value value="B"/><Value value="C"/></DataField>
)P", R"P(<GeneralRegressionModel modelType="multinomialLogistic" functionName="classification"><MiningSchema><MiningField name="x1"/><MiningField name="label" usageType="predicted"/></MiningSchema>
<ParameterList><Parameter name="p0"/><Parameter name="p1"/></ParameterList>
<CovariateList><Predictor name="x1"/></CovariateList>
<PPMatrix><PPCell value="1" predictorName="x1" parameterName="p1"/></PPMatrix>
<ParamMatrix>
<PCell parameterName="p0" targetCategory="A" df="1" beta="0"/>
<PCell parameterName="p0" targetCategory="A " df="1" beta="1"/>
</ParamMatrix>
</GeneralRegressionModel>
)P");
      expect("engine-entry-pc-merged", rule, doc, {"E-KEY-DUPLICATE", "W-CATEGORY-TRAILING-BLANKS"});
      engine_message("engine-entry-pc-merged", doc, 14,
                     "PCell \"A \" and \"A\" of the PCells of one parameter are one class of the categorical string target once read without their trailing blanks (DataDictionary.html: \"Trailing blanks in categorical input values are not significant\"; Transformations.html: \"it is an error if the table entries used for matching are not unique\"; P6.28, D69)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x1" optype="continuous" dataType="double"></DataField>
<DataField name="label" optype="categorical" dataType="double"><Value value="0"/><Value value="1"/></DataField>
)P", R"P(<GeneralRegressionModel modelType="multinomialLogistic" functionName="classification"><MiningSchema><MiningField name="x1"/><MiningField name="label" usageType="predicted"/></MiningSchema>
<ParameterList><Parameter name="p0"/><Parameter name="p1"/></ParameterList>
<CovariateList><Predictor name="x1"/></CovariateList>
<PPMatrix><PPCell value="1" predictorName="x1" parameterName="p1"/></PPMatrix>
<ParamMatrix>
<PCell parameterName="p0" targetCategory="0" df="1" beta="0"/>
<PCell parameterName="p0" targetCategory="-0" df="1" beta="1"/>
</ParamMatrix>
</GeneralRegressionModel>
)P");
      expect("engine-entry-pc-double-zero", rule, doc, {"E-KEY-DUPLICATE"});
      engine_message("engine-entry-pc-double-zero", doc, 14,
                     "GeneralRegressionModel: PCell targetCategory \"-0\" and \"0\" of parameter \"p0\" are one class of the target (XML Schema 1.1 Part 2 §3.3.5: \"0 = -0 ... equivalent for purposes of enumerations\"; GeneralRegression.html: a PCell \"for each parameter and target category\"; P6.37, D83)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x1" optype="continuous" dataType="double"></DataField>
<DataField name="label" optype="categorical" dataType="string"><Value value="A"/><Value value="B"/><Value value="C"/></DataField>
)P", R"P(<GeneralRegressionModel modelType="multinomialLogistic" functionName="classification"><MiningSchema><MiningField name="x1"/><MiningField name="label" usageType="predicted"/></MiningSchema>
<ParameterList><Parameter name="p0"/><Parameter name="p1"/></ParameterList>
<CovariateList><Predictor name="x1"/></CovariateList>
<PPMatrix><PPCell value="1" predictorName="x1" parameterName="p1"/></PPMatrix>
<ParamMatrix>
<PCell parameterName="p0" targetCategory="A" df="1" beta="0"/>
<PCell parameterName="p1" df="1" beta="1"/>
<PCell parameterName="p1" df="1" beta="2"/>
</ParamMatrix>
</GeneralRegressionModel>
)P");
      expect("engine-entry-pc-shared-twice", rule, doc, {"E-KEY-DUPLICATE"});
      engine_message("engine-entry-pc-shared-twice", doc, 15,
                     "GeneralRegressionModel: PCells of parameter \"p1\" without targetCategory twice (GeneralRegression.html, PCell: \"The optional targetCategory and required parameterName attributes determine the cell's location in the Parameter matrix\"; one entry per class: P6.39, D84)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x1" optype="continuous" dataType="double"></DataField>
<DataField name="label" optype="categorical" dataType="string"><Value value="A"/><Value value="B"/><Value value="C"/></DataField>
)P", R"P(<GeneralRegressionModel modelType="multinomialLogistic" functionName="classification"><MiningSchema><MiningField name="x1"/><MiningField name="label" usageType="predicted"/></MiningSchema>
<ParameterList><Parameter name="p0"/><Parameter name="p1"/></ParameterList>
<CovariateList><Predictor name="x1"/></CovariateList>
<PPMatrix><PPCell value="1" predictorName="x1" parameterName="p1"/></PPMatrix>
<ParamMatrix>
<PCell parameterName="p0" targetCategory="A" df="1" beta="0"/>
<PCell parameterName="p1" targetCategory="A " df="1" beta="1"/>
</ParamMatrix>
</GeneralRegressionModel>
)P");
      expect("engine-entry-pc-merged-other-param-ok", rule, doc, {"W-CATEGORY-TRAILING-BLANKS"});
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x1" optype="continuous" dataType="double"></DataField>
<DataField name="label" optype="categorical" dataType="string"><Value value="1"/><Value value="1.0"/><Value value="2"/></DataField>
)P", R"P(<GeneralRegressionModel modelType="multinomialLogistic" functionName="classification"><MiningSchema><MiningField name="x1"/><MiningField name="label" usageType="predicted"/></MiningSchema>
<ParameterList><Parameter name="p0"/><Parameter name="p1"/></ParameterList>
<CovariateList><Predictor name="x1"/></CovariateList>
<PPMatrix><PPCell value="1" predictorName="x1" parameterName="p1"/></PPMatrix>
<ParamMatrix>
<PCell parameterName="p0" targetCategory="1" df="1" beta="0"/>
<PCell parameterName="p0" targetCategory="1.0" df="1" beta="1"/>
</ParamMatrix>
</GeneralRegressionModel>
)P");
      expect("engine-entry-pc-string-k1-ok", rule, doc, {});
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="string"></DataField>
)P", R"P(<NeuralNetwork functionName="classification" activationFunction="identity"><MiningSchema><MiningField name="x"/><MiningField name="c" usageType="target"/></MiningSchema>
<NeuralInputs><NeuralInput id="i0"><DerivedField optype="continuous" dataType="double"><FieldRef field="x"/></DerivedField></NeuralInput></NeuralInputs>
<NeuralLayer outputLayerNormalizationMethod="softmax"><Neuron id="o0" bias="0"><Con from="i0" weight="1"/></Neuron><Neuron id="o1" bias="1"><Con from="i0" weight="1"/></Neuron><Neuron id="o2" bias="2"><Con from="i0" weight="1"/></Neuron></NeuralLayer>
<NeuralOutputs>
<NeuralOutput outputNeuron="o0"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="c" value="a"/></DerivedField></NeuralOutput>
<NeuralOutput outputNeuron="o1"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="c" value="b"/></DerivedField></NeuralOutput>
<NeuralOutput outputNeuron="o2"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="c" value="a"/></DerivedField></NeuralOutput>
</NeuralOutputs>
</NeuralNetwork>
)P");
      expect("engine-entry-nn-same", rule, doc, {"E-KEY-DUPLICATE"});
      engine_message("engine-entry-nn-same", doc, 14,
                     "NeuralNetwork: NeuralOutputs of field \"c\" 1 and 3 name class \"a\" twice (NeuralNetwork.html: \"the scoring procedure must apply the inverse of the normalization in order to map the neuron activation to a value in the original domain\", and the inverse of two NormDiscrete outputs of one value of one target field maps two activations onto one class; one entry per class: P6.39, D84)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="string"></DataField>
)P", R"P(<NeuralNetwork functionName="classification" activationFunction="identity"><MiningSchema><MiningField name="x"/><MiningField name="c" usageType="target"/></MiningSchema>
<NeuralInputs><NeuralInput id="i0"><DerivedField optype="continuous" dataType="double"><FieldRef field="x"/></DerivedField></NeuralInput></NeuralInputs>
<NeuralLayer outputLayerNormalizationMethod="softmax"><Neuron id="o0" bias="0"><Con from="i0" weight="1"/></Neuron><Neuron id="o1" bias="1"><Con from="i0" weight="1"/></Neuron></NeuralLayer>
<NeuralOutputs>
<NeuralOutput outputNeuron="o0"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="c" value="a"/></DerivedField></NeuralOutput>
<NeuralOutput outputNeuron="o1"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="c" value="a "/></DerivedField></NeuralOutput>
</NeuralOutputs>
</NeuralNetwork>
)P");
      expect("engine-entry-nn-merged", rule, doc, {"E-KEY-DUPLICATE", "W-CATEGORY-TRAILING-BLANKS"});
      engine_message("engine-entry-nn-merged", doc, 13,
                     "NormDiscrete \"a \" and \"a\" of the NeuralOutputs are one class of the categorical string target once read without their trailing blanks (DataDictionary.html: \"Trailing blanks in categorical input values are not significant\"; Transformations.html: \"it is an error if the table entries used for matching are not unique\"; P6.28, D69)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="integer"></DataField>
)P", R"P(<NeuralNetwork functionName="classification" activationFunction="identity"><MiningSchema><MiningField name="x"/><MiningField name="c" usageType="target"/></MiningSchema>
<NeuralInputs><NeuralInput id="i0"><DerivedField optype="continuous" dataType="double"><FieldRef field="x"/></DerivedField></NeuralInput></NeuralInputs>
<NeuralLayer outputLayerNormalizationMethod="softmax"><Neuron id="o0" bias="0"><Con from="i0" weight="1"/></Neuron><Neuron id="o1" bias="1"><Con from="i0" weight="1"/></Neuron></NeuralLayer>
<NeuralOutputs>
<NeuralOutput outputNeuron="o0"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="c" value="1"/></DerivedField></NeuralOutput>
<NeuralOutput outputNeuron="o1"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="c" value="1.0"/></DerivedField></NeuralOutput>
</NeuralOutputs>
</NeuralNetwork>
)P");
      expect("engine-entry-nn-int-k1", rule, doc, {"E-KEY-DUPLICATE", "W-TEXT-WIDENED"});
      engine_message("engine-entry-nn-int-k1", doc, 13,
                     "NeuralNetwork: NeuralOutputs of field \"c\" 1 and 2 name class \"1\" twice (written \"1\" and \"1.0\") (NeuralNetwork.html: \"the scoring procedure must apply the inverse of the normalization in order to map the neuron activation to a value in the original domain\", and the inverse of two NormDiscrete outputs of one value of one target field maps two activations onto one class; one entry per class: P6.39, D84)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="string"></DataField>
<DataField name="d" optype="categorical" dataType="string"></DataField>
)P", R"P(<NeuralNetwork functionName="classification" activationFunction="identity"><MiningSchema><MiningField name="x"/><MiningField name="c" usageType="target"/><MiningField name="d" usageType="target"/></MiningSchema>
<NeuralInputs><NeuralInput id="i0"><DerivedField optype="continuous" dataType="double"><FieldRef field="x"/></DerivedField></NeuralInput></NeuralInputs>
<NeuralLayer outputLayerNormalizationMethod="softmax"><Neuron id="o0" bias="0"><Con from="i0" weight="1"/></Neuron><Neuron id="o1" bias="1"><Con from="i0" weight="1"/></Neuron><Neuron id="o2" bias="2"><Con from="i0" weight="1"/></Neuron><Neuron id="o3" bias="3"><Con from="i0" weight="1"/></Neuron></NeuralLayer>
<NeuralOutputs>
<NeuralOutput outputNeuron="o0"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="c" value="a"/></DerivedField></NeuralOutput>
<NeuralOutput outputNeuron="o1"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="c" value="b"/></DerivedField></NeuralOutput>
<NeuralOutput outputNeuron="o2"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="d" value="a"/></DerivedField></NeuralOutput>
<NeuralOutput outputNeuron="o3"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="d" value="a"/></DerivedField></NeuralOutput>
</NeuralOutputs>
</NeuralNetwork>
)P");
      expect("engine-entry-nn-second-target-twice", rule, doc, {"E-KEY-DUPLICATE"});
      engine_message("engine-entry-nn-second-target-twice", doc, 16,
                     "NeuralNetwork: NeuralOutputs of field \"d\" 1 and 2 name class \"a\" twice (NeuralNetwork.html: \"the scoring procedure must apply the inverse of the normalization in order to map the neuron activation to a value in the original domain\", and the inverse of two NormDiscrete outputs of one value of one target field maps two activations onto one class; one entry per class: P6.39, D84)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="string"></DataField>
<DataField name="d" optype="categorical" dataType="string"></DataField>
)P", R"P(<NeuralNetwork functionName="classification" activationFunction="identity"><MiningSchema><MiningField name="x"/><MiningField name="c" usageType="target"/><MiningField name="d" usageType="target"/></MiningSchema>
<NeuralInputs><NeuralInput id="i0"><DerivedField optype="continuous" dataType="double"><FieldRef field="x"/></DerivedField></NeuralInput></NeuralInputs>
<NeuralLayer outputLayerNormalizationMethod="softmax"><Neuron id="o0" bias="0"><Con from="i0" weight="1"/></Neuron><Neuron id="o1" bias="1"><Con from="i0" weight="1"/></Neuron><Neuron id="o2" bias="2"><Con from="i0" weight="1"/></Neuron><Neuron id="o3" bias="3"><Con from="i0" weight="1"/></Neuron></NeuralLayer>
<NeuralOutputs>
<NeuralOutput outputNeuron="o0"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="c" value="a"/></DerivedField></NeuralOutput>
<NeuralOutput outputNeuron="o1"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="c" value="b"/></DerivedField></NeuralOutput>
<NeuralOutput outputNeuron="o2"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="d" value="a"/></DerivedField></NeuralOutput>
<NeuralOutput outputNeuron="o3"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="d" value="a "/></DerivedField></NeuralOutput>
</NeuralOutputs>
</NeuralNetwork>
)P");
      expect("engine-entry-nn-second-target-merged", rule, doc, {"W-CATEGORY-TRAILING-BLANKS", "W-NEURAL-TARGET-UNEXPOSED"});
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="string"></DataField>
<DataField name="d" optype="categorical" dataType="string"></DataField>
)P", R"P(<NeuralNetwork functionName="classification" activationFunction="identity"><MiningSchema><MiningField name="x"/><MiningField name="c" usageType="target"/><MiningField name="d" usageType="target"/></MiningSchema>
<NeuralInputs><NeuralInput id="i0"><DerivedField optype="continuous" dataType="double"><FieldRef field="x"/></DerivedField></NeuralInput></NeuralInputs>
<NeuralLayer outputLayerNormalizationMethod="softmax"><Neuron id="o0" bias="0"><Con from="i0" weight="1"/></Neuron><Neuron id="o1" bias="1"><Con from="i0" weight="1"/></Neuron><Neuron id="o2" bias="2"><Con from="i0" weight="1"/></Neuron><Neuron id="o3" bias="3"><Con from="i0" weight="1"/></Neuron></NeuralLayer>
<NeuralOutputs>
<NeuralOutput outputNeuron="o0"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="c" value="a"/></DerivedField></NeuralOutput>
<NeuralOutput outputNeuron="o1"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="c" value="b"/></DerivedField></NeuralOutput>
<NeuralOutput outputNeuron="o2"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="d" value="a"/></DerivedField></NeuralOutput>
<NeuralOutput outputNeuron="o3"><DerivedField optype="categorical" dataType="string"><NormDiscrete field="d" value="b"/></DerivedField></NeuralOutput>
</NeuralOutputs>
</NeuralNetwork>
)P");
      expect("engine-entry-nn-two-targets-share-ok", rule, doc, {});
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="string"></DataField>
)P", R"P(<SupportVectorMachineModel functionName="classification" classificationMethod="OneAgainstAll" svmRepresentation="Coefficients"><MiningSchema><MiningField name="x"/><MiningField name="c" usageType="target"/></MiningSchema>
<LinearKernelType/>
<VectorDictionary><VectorFields><FieldRef field="x"/></VectorFields></VectorDictionary>
<SupportVectorMachine targetCategory="a"><Coefficients absoluteValue="0"><Coefficient value="1"/></Coefficients></SupportVectorMachine>
<SupportVectorMachine targetCategory="b"><Coefficients absoluteValue="0"><Coefficient value="1"/></Coefficients></SupportVectorMachine>
<SupportVectorMachine targetCategory="a"><Coefficients absoluteValue="0"><Coefficient value="1"/></Coefficients></SupportVectorMachine>
</SupportVectorMachineModel>
)P");
      expect("engine-entry-svm-ova-same", rule, doc, {"E-KEY-DUPLICATE"});
      engine_message("engine-entry-svm-ova-same", doc, 13,
                     "SupportVectorMachineModel: SupportVectorMachines 1 and 3 name class \"a\" of target \"c\" twice (SupportVectorMachine.html, one-against-all: \"In this method, for n classes, there are exactly n SupportVectorMachine elements\"; one machine per class: P6.40, D87)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="string"></DataField>
)P", R"P(<SupportVectorMachineModel functionName="classification" classificationMethod="OneAgainstOne" svmRepresentation="Coefficients"><MiningSchema><MiningField name="x"/><MiningField name="c" usageType="target"/></MiningSchema>
<LinearKernelType/>
<VectorDictionary><VectorFields><FieldRef field="x"/></VectorFields></VectorDictionary>
<SupportVectorMachine targetCategory="a" alternateTargetCategory="b"><Coefficients absoluteValue="0"><Coefficient value="1"/></Coefficients></SupportVectorMachine>
<SupportVectorMachine targetCategory="b" alternateTargetCategory="b"><Coefficients absoluteValue="0"><Coefficient value="1"/></Coefficients></SupportVectorMachine>
</SupportVectorMachineModel>
)P");
      expect("engine-entry-svm-ovo-same", rule, doc, {"E-KEY-DUPLICATE"});
      engine_message("engine-entry-svm-ovo-same", doc, 12,
                     "SupportVectorMachineModel: SupportVectorMachine 2's targetCategory and alternateTargetCategory name class \"b\" of target \"c\" twice (SupportVectorMachine.html: \"each SVM is trained on data from two classes. The first class is represented by the targetCategory attribute and the second class by the alternateTargetCategory attribute\"; two classes per machine: P6.40, D87)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="string"></DataField>
)P", R"P(<SupportVectorMachineModel functionName="classification" classificationMethod="OneAgainstAll" svmRepresentation="Coefficients"><MiningSchema><MiningField name="x"/><MiningField name="c" usageType="target"/></MiningSchema>
<LinearKernelType/>
<VectorDictionary><VectorFields><FieldRef field="x"/></VectorFields></VectorDictionary>
<SupportVectorMachine targetCategory="a" alternateTargetCategory="a "><Coefficients absoluteValue="0"><Coefficient value="1"/></Coefficients></SupportVectorMachine>
</SupportVectorMachineModel>
)P");
      expect("engine-entry-svm-one-merged", rule, doc, {"E-KEY-DUPLICATE", "W-CATEGORY-TRAILING-BLANKS"});
      engine_message("engine-entry-svm-one-merged", doc, 11,
                     "SupportVectorMachine \"a\" and \"a \" of a SupportVectorMachine's targetCategory and alternateTargetCategory are one class of the categorical string target once read without their trailing blanks (DataDictionary.html: \"Trailing blanks in categorical input values are not significant\"; Transformations.html: \"it is an error if the table entries used for matching are not unique\"; P6.28, D69)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="string"></DataField>
)P", R"P(<SupportVectorMachineModel functionName="classification" classificationMethod="OneAgainstAll" svmRepresentation="Coefficients" alternateBinaryTargetCategory="a"><MiningSchema><MiningField name="x"/><MiningField name="c" usageType="target"/></MiningSchema>
<LinearKernelType/>
<VectorDictionary><VectorFields><FieldRef field="x"/></VectorFields></VectorDictionary>
<SupportVectorMachine targetCategory="a"><Coefficients absoluteValue="0"><Coefficient value="1"/></Coefficients></SupportVectorMachine>
</SupportVectorMachineModel>
)P");
      expect("engine-entry-svm-binary-alt-same", rule, doc, {"E-KEY-DUPLICATE"});
      engine_message("engine-entry-svm-binary-alt-same", doc, 11,
                     "SupportVectorMachineModel: SupportVectorMachine 1's targetCategory and alternateTargetCategory name class \"a\" of target \"c\" twice (SupportVectorMachine.html: \"each SVM is trained on data from two classes. The first class is represented by the targetCategory attribute and the second class by the alternateTargetCategory attribute\"; two classes per machine: P6.40, D87)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="integer"></DataField>
)P", R"P(<SupportVectorMachineModel functionName="classification" classificationMethod="OneAgainstAll" svmRepresentation="Coefficients"><MiningSchema><MiningField name="x"/><MiningField name="c" usageType="target"/></MiningSchema>
<LinearKernelType/>
<VectorDictionary><VectorFields><FieldRef field="x"/></VectorFields></VectorDictionary>
<SupportVectorMachine targetCategory="1" alternateTargetCategory="1.0"><Coefficients absoluteValue="0"><Coefficient value="1"/></Coefficients></SupportVectorMachine>
</SupportVectorMachineModel>
)P");
      expect("engine-entry-svm-one-int-k1", rule, doc, {"E-KEY-DUPLICATE", "W-TEXT-WIDENED"});
      engine_message("engine-entry-svm-one-int-k1", doc, 11,
                     "SupportVectorMachineModel: SupportVectorMachine 1's targetCategory and alternateTargetCategory name class \"1\" of target \"c\" twice (written \"1\" and \"1.0\") (SupportVectorMachine.html: \"each SVM is trained on data from two classes. The first class is represented by the targetCategory attribute and the second class by the alternateTargetCategory attribute\"; two classes per machine: P6.40, D87)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="string"></DataField>
)P", R"P(<SupportVectorMachineModel functionName="classification" classificationMethod="OneAgainstAll" svmRepresentation="Coefficients"><MiningSchema><MiningField name="x"/><MiningField name="c" usageType="target"/></MiningSchema>
<LinearKernelType/>
<VectorDictionary><VectorFields><FieldRef field="x"/></VectorFields></VectorDictionary>
<SupportVectorMachine targetCategory="a"><Coefficients absoluteValue="0"><Coefficient value="1"/></Coefficients></SupportVectorMachine>
<SupportVectorMachine targetCategory="b"><Coefficients absoluteValue="0"><Coefficient value="1"/></Coefficients></SupportVectorMachine>
</SupportVectorMachineModel>
)P");
      expect("engine-entry-svm-ova-ok", rule, doc, {});
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="string"><Value value="a"/><Value value="a"/><Value value="b"/></DataField>
)P", R"P(<SupportVectorMachineModel functionName="classification" svmRepresentation="Coefficients"><MiningSchema><MiningField name="x"/><MiningField name="c" usageType="target"/></MiningSchema>
<LinearKernelType/>
<VectorDictionary><VectorFields><FieldRef field="x"/></VectorFields></VectorDictionary>
<SupportVectorMachine targetCategory="a"><Coefficients absoluteValue="0"><Coefficient value="1"/></Coefficients></SupportVectorMachine>
</SupportVectorMachineModel>
)P");
      expect("engine-entry-svm-dd-alternate-string-ok", rule, doc, {});
    }
    {
      const std::string doc = pmml(R"P(<DataField name="item" optype="categorical" dataType="string"></DataField>
)P", R"P(<AssociationModel functionName="associationRules" numberOfTransactions="2" minimumSupport="0.1" minimumConfidence="0.1" numberOfItems="2" numberOfItemsets="2" numberOfRules="1"><MiningSchema><MiningField name="item"/></MiningSchema>
<Item id="1" value="a"/>
<Item id="2" value="b"/>
<Item id="1" value="c"/>
<Itemset id="s1"><ItemRef itemRef="1"/></Itemset>
<Itemset id="s2"><ItemRef itemRef="2"/></Itemset>
<AssociationRule antecedent="s1" consequent="s2" support="0.5" confidence="0.5"/>
</AssociationModel>
)P");
      expect("engine-entry-as-item-twice", rule, doc, {"E-KEY-DUPLICATE"});
      engine_message("engine-entry-as-item-twice", doc, 10,
                     "AssociationModel: Items 1 and 3 name id \"1\" twice (AssociationRules.html: \"Obviously the id of an Item must be unique\"; one element per id: P6.51, B123)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="item" optype="categorical" dataType="string"></DataField>
)P", R"P(<AssociationModel functionName="associationRules" numberOfTransactions="2" minimumSupport="0.1" minimumConfidence="0.1" numberOfItems="2" numberOfItemsets="2" numberOfRules="1"><MiningSchema><MiningField name="item"/></MiningSchema>
<Item id="1" value="a"/>
<Item id="2" value="b"/>
<Itemset id="s1"><ItemRef itemRef="1"/></Itemset>
<Itemset id="s2"><ItemRef itemRef="2"/></Itemset>
<Itemset id="s1"><ItemRef itemRef="2"/></Itemset>
<AssociationRule antecedent="s1" consequent="s2" support="0.5" confidence="0.5"/>
</AssociationModel>
)P");
      expect("engine-entry-as-itemset-twice", rule, doc, {"E-KEY-DUPLICATE"});
      engine_message("engine-entry-as-itemset-twice", doc, 12,
                     "AssociationModel: Itemsets 1 and 3 name id \"s1\" twice (AssociationRules.html: Itemset@id \"An identification to uniquely identify an Itemset\"; one element per id: P6.51, B123)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="item" optype="categorical" dataType="string"></DataField>
)P", R"P(<AssociationModel functionName="associationRules" numberOfTransactions="2" minimumSupport="0.1" minimumConfidence="0.1" numberOfItems="2" numberOfItemsets="2" numberOfRules="1"><MiningSchema><MiningField name="item"/></MiningSchema>
<Item id="1" value="a"/>
<Item id="2" value="b"/>
<Itemset id="s1"><ItemRef itemRef="1"/></Itemset>
<Itemset id="s2"><ItemRef itemRef="2"/></Itemset>
<AssociationRule antecedent="s1" consequent="s2" support="0.5" confidence="0.5"/>
</AssociationModel>
)P");
      expect("engine-entry-as-ok", rule, doc, {});
    }
    // ---- Design item P6.62 (decision (27a)): MapValues rows of one key
    // (B42) and AssociationRules of one id (P6.56), which the engine and the
    // report both raised in their own words, have one rule and one message
    // (bind::OneRowPerKey, bind::OneRulePerId; the engine's side:
    // test/strict_parse.cc, the same texts), at the later entry's line.
    {
      // The line of the first occurrence of `marker` in `doc`, from 1.
      const auto line_at = [](const std::string& doc, const std::string& marker) {
        return static_cast<std::uint32_t>(1 + std::count(doc.begin(), doc.begin() + doc.find(marker), '\n'));
      };
      const std::string map_rule =
          "Transformations.html (MapValues): \"it is an error if the table entries used for matching are not "
          "unique\" (B42; P6.62)";
      const auto map_doc = [](const std::string& field, const std::string& rows) {
        return pmml(kNum, td(derived("u", "string",
                                     "<MapValues outputColumn=\"out\"><FieldColumnPair field=\"" + field +
                                         "\" column=\"in\"/><FieldColumnPair field=\"s\" column=\"t\"/>"
                                         "<InlineTable>\n" +
                                         rows + "</InlineTable></MapValues>",
                                     "categorical")) +
                              regression(kMining));
      };
      const auto map_row = [](const std::string& in, const std::string& t, const std::string& out) {
        return "<row><in>" + in + "</in><t>" + t + "</t><out>" + out + "</out></row>\n";
      };
      {
        const std::string doc = map_doc("i", map_row("1", "a", "r1") + map_row("3", "a", "r2") +
                                                 map_row("3.0", "a", "r3"));
        expect("p6.62-mapvalues-typed", map_rule, doc, {"W-TEXT-WIDENED", "E-KEY-DUPLICATE"});
        engine_message("p6.62-mapvalues-typed", doc, line_at(doc, "r3"),
                       "MapValues: InlineTable rows 2 and 3 name key <in>3</in> <t>a</t> twice (written <in>3</in> "
                       "<t>a</t> and <in>3.0</in> <t>a</t>) (Transformations.html: \"it is an error if the table "
                       "entries used for matching are not unique\"; one row per key once typed: B42)");
      }
      {
        const std::string doc = map_doc("s", map_row("x", "a", "r1") + map_row("x", "b", "r2") +
                                                 map_row("y", "a", "r3") + map_row("x", "b", "r4"));
        expect("p6.62-mapvalues-same", map_rule, doc, {"E-KEY-DUPLICATE"});
        engine_message("p6.62-mapvalues-same", doc, line_at(doc, "r4"),
                       "MapValues: InlineTable rows 2 and 4 name key <in>x</in> <t>b</t> twice (Transformations.html: "
                       "\"it is an error if the table entries used for matching are not unique\"; one row per key "
                       "once typed: B42)");
      }
      {
        // One column differs: two keys.
        const std::string doc = map_doc("s", map_row("x", "a", "r1") + map_row("x", "b", "r2"));
        expect("p6.62-mapvalues-ok", map_rule, doc, {});
      }
      const std::string id_rule =
          "AssociationRules.html: AssociationRule@id \"An identification to uniquely identify an association rule\" "
          "(P6.56, decision (23a); P6.62)";
      const auto rules_doc = [](const std::string& rules) {
        return pmml(R"P(<DataField name="item" optype="categorical" dataType="string"></DataField>
)P", R"P(<AssociationModel functionName="associationRules" numberOfTransactions="2" minimumSupport="0.1" minimumConfidence="0.1" numberOfItems="2" numberOfItemsets="2" numberOfRules="2"><MiningSchema><MiningField name="item"/></MiningSchema>
<Item id="1" value="a"/>
<Item id="2" value="b"/>
<Itemset id="s1"><ItemRef itemRef="1"/></Itemset>
<Itemset id="s2"><ItemRef itemRef="2"/></Itemset>
)P" + rules + "</AssociationModel>\n");
      };
      const auto as_rule = [](const std::string& attributes) {
        return "<AssociationRule " + attributes + " antecedent=\"s1\" consequent=\"s2\" support=\"0.5\" "
               "confidence=\"0.5\"/>\n";
      };
      const std::string basis =
          " (AssociationRules.html: id \"An identification to uniquely identify an association rule\"; one element "
          "per id: P6.56, decision (23a))";
      {
        const std::string doc = rules_doc(as_rule("id=\"R1\"") + as_rule("id=\"R2\"") + as_rule("id=\"R1\""));
        expect("p6.62-rule-twice", id_rule, doc, {"E-KEY-DUPLICATE"});
        engine_message("p6.62-rule-twice", doc, line_at(doc, "<AssociationRule id=\"R1\"") + 2,
                       "AssociationModel: AssociationRules 1 and 3 name id \"R1\" twice" + basis);
      }
      {
        // A rule without id is known by its position (entityId).
        const std::string doc = rules_doc(as_rule("") + as_rule("id=\"1\""));
        expect("p6.62-rule-positional-first", id_rule, doc, {"E-KEY-DUPLICATE"});
        engine_message("p6.62-rule-positional-first", doc, line_at(doc, "id=\"1\" antecedent"),
                       "AssociationModel: AssociationRules 1 and 2 name id \"1\" twice (rule 1 has no id: its "
                       "position)" + basis);
      }
      {
        const std::string doc = rules_doc(as_rule("id=\"2\"") + as_rule(""));
        expect("p6.62-rule-positional-later", id_rule, doc, {"E-KEY-DUPLICATE"});
        engine_message("p6.62-rule-positional-later", doc, line_at(doc, "id=\"2\" antecedent") + 1,
                       "AssociationModel: AssociationRules 1 and 2 name id \"2\" twice (rule 2 has no id: its "
                       "position)" + basis);
      }
      {
        // Ids are xs:string: "R1" and "R1 " are two; two rules without id two.
        const std::string doc = rules_doc(as_rule("id=\"R1\"") + as_rule("id=\"R1 \"") + as_rule("") + as_rule(""));
        expect("p6.62-rule-ok", id_rule, doc, {});
      }
    }
    // ---- Design item P6.63 (decision (28a), B141): one text, one reading.
    // A key or value text with trailing blanks of a categorical string input
    // written twice identically is one text twice, in the engine as in the
    // report (lexical::without_trailing_blanks_distinct; the MapValues guard;
    // the engine's side: test/strict_parse.cc blank_text_twice). Distinct
    // texts keep the P6.6b guard. (28b): E-KEY-NAN, one rule and one message
    // per site (bind::is_nan_key_text).
    {
      const auto line_at = [](const std::string& doc, const std::string& marker) {
        return static_cast<std::uint32_t>(1 + std::count(doc.begin(), doc.begin() + doc.find(marker), '\n'));
      };
      const std::string map_rule =
          "Transformations.html (MapValues): \"it is an error if the table entries used for matching are not "
          "unique\" (B42); one text, one reading (P6.63, B141)";
      const auto map_doc = [](const std::string& field, const std::string& rows) {
        return pmml(kNum, td(derived("u", "string",
                                     "<MapValues outputColumn=\"out\"><FieldColumnPair field=\"" + field +
                                         "\" column=\"in\"/><InlineTable>\n" + rows + "</InlineTable></MapValues>",
                                     "categorical")) +
                              regression(kMining));
      };
      const auto map_row = [](const std::string& in, const std::string& out) {
        return "<row><in>" + in + "</in><out>" + out + "</out></row>\n";
      };
      const std::string mv_basis =
          " (Transformations.html: \"it is an error if the table entries used for matching are not unique\"; one "
          "row per key once typed: B42)";
      {
        const std::string doc = map_doc("s", map_row("a ", "r1") + map_row("b", "r2") + map_row("a ", "r3"));
        expect("p6.63-mapvalues-blank-twice", map_rule, doc,
               {"W-CATEGORY-TRAILING-BLANKS", "W-CATEGORY-TRAILING-BLANKS", "E-KEY-DUPLICATE"});
        engine_message("p6.63-mapvalues-blank-twice", doc, line_at(doc, "r3"),
                       "MapValues: InlineTable rows 1 and 3 name key <in>a </in> twice" + mv_basis);
      }
      {
        const std::string doc = map_doc("s", map_row("a", "r1") + map_row("a ", "r2") + map_row("a\t", "r3"));
        expect("p6.63-mapvalues-blank-distinct", map_rule, doc,
               {"W-CATEGORY-TRAILING-BLANKS", "W-CATEGORY-TRAILING-BLANKS"});
      }
      const std::string cp_rule =
          "Regression.html: \"it must not have multiple CategoricalPredictors with the same pair of name and value\" "
          "(P6.40); one text, one reading (P6.63, B141)";
      const auto cp_doc = [](const std::string& first, const std::string& second) {
        return pmml(kNum, "<RegressionModel modelName=\"m\" functionName=\"regression\">\n<MiningSchema>" + kMining +
                              "</MiningSchema>\n<RegressionTable intercept=\"0\">\n<CategoricalPredictor name=\"s\" "
                              "value=\"" +
                              first + "\" coefficient=\"1\"/>\n<CategoricalPredictor name=\"s\" value=\"" + second +
                              "\" coefficient=\"2\"/>\n</RegressionTable>\n</RegressionModel>\n");
      };
      {
        const std::string doc = cp_doc("a ", "a ");
        expect("p6.63-cp-blank-twice", cp_rule, doc,
               {"W-CATEGORY-TRAILING-BLANKS", "W-CATEGORY-TRAILING-BLANKS", "E-KEY-DUPLICATE"});
        engine_message("p6.63-cp-blank-twice", doc, line_at(doc, "coefficient=\"2\""),
                       "RegressionModel: RegressionTable 1 CategoricalPredictors 1 and 2 of field \"s\" name value "
                       "\"a \" twice (Regression.html: \"it must not have multiple CategoricalPredictors with the "
                       "same pair of name and value\"; one entry per value: P6.40, D88)");
      }
      expect("p6.63-cp-blank-distinct", cp_rule, cp_doc("a", "a "), {"W-CATEGORY-TRAILING-BLANKS"});
      const std::string nan_rule = "§2.7, D26: a NaN key is a load error; one rule, one message (P6.63, (28b))";
      {
        const std::string doc = map_doc("x", map_row("1", "r1") + map_row("NaN", "r2"));
        expect("p6.63-nan-mapvalues", nan_rule, doc, {"E-KEY-NAN"});
        engine_message("p6.63-nan-mapvalues", doc, line_at(doc, "r2"),
                       "MapValues: InlineTable row 2 has the key cell <in>NaN</in>, a NaN, which matches no input "
                       "(§2.7, D26: a NaN key is a load error)",
                       "E-KEY-NAN");
      }
      {
        const std::string doc = pmml(kNum, tree(kTree,
                                                "<SimpleSetPredicate field=\"x\" booleanOperator=\"isIn\">\n<Array "
                                                "type=\"real\">1 NaN</Array></SimpleSetPredicate>"));
        expect("p6.63-nan-set", nan_rule, doc, {"E-KEY-NAN"});
        engine_message("p6.63-nan-set", doc, line_at(doc, "<Array"),
                       "SimpleSetPredicate field=\"x\": Array member 2 \"NaN\" is NaN, which matches no input (§2.7, "
                       "D26: a NaN key is a load error)",
                       "E-KEY-NAN");
      }
    }
    // ---- Design item P6.64 (decision (29a)): one property per value of a
    // DataField. A Value listed twice under two properties is the engine's
    // E-KEY-DUPLICATE (DataField::read_values), reported by its rule and
    // message (bind::OnePropertyPerValue) at the later Value; one value by
    // the field's type (§3.4 K1), a string's as written (the engine's side:
    // test/strict_parse.cc datafield_value_properties).
    {
      const std::string rule =
          "DataDictionary.html: \"Mining models distinguish three properties of values\", \"Valid value: A value "
          "which is neither missing nor invalid\"; one property per value (P6.64, decision (29a))";
      const std::string basis =
          " (DataDictionary.html: \"Mining models distinguish three properties of values\", \"Valid value: A value "
          "which is neither missing nor invalid\"; one property per value: P6.64, decision (29a))";
      const auto value = [](const std::string& text, const std::string& property) {
        return "\n<Value value=\"" + text + "\"" + (property.empty() ? "" : " property=\"" + property + "\"") + "/>";
      };
      // The DataField x of type `type` with `values`, beside kNum's others.
      const auto doc = [](const std::string& type, const std::string& optype, const std::string& values) {
        return pmml(field("x", type, optype, values + "\n") + field("i", "integer") +
                        field("s", "string", "categorical") + field("b", "boolean", "categorical") +
                        field("y", "double") + field("c", "string", "categorical"),
                    regression(kMining));
      };
      // The DataField's own line is 5: its Values are on lines 6, 7, ...
      {
        const std::string d = doc("string", "categorical", value("a", "") + value("b", "") + value("a", "invalid"));
        expect("p6.64-string-valid-invalid", rule, d, {"E-KEY-DUPLICATE"});
        engine_message("p6.64-string-valid-invalid", d, 8,
                       "DataField \"x\": Values 1 and 3 name value \"a\" twice, as valid and as invalid" + basis);
      }
      {
        const std::string d = doc("string", "categorical", value("a ", "") + value("a ", "missing"));
        expect("p6.64-string-blank-valid-missing", rule, d,
               {"W-CATEGORY-TRAILING-BLANKS", "W-CATEGORY-TRAILING-BLANKS", "E-KEY-DUPLICATE"});
        engine_message("p6.64-string-blank-valid-missing", d, 7,
                       "DataField \"x\": Values 1 and 2 name value \"a \" twice, as valid and as missing" + basis);
      }
      {
        const std::string d = doc("double", "continuous", value("-999", "missing") + value("-999.0", "valid"));
        expect("p6.64-double-missing-valid", rule, d, {"E-KEY-DUPLICATE"});
        engine_message("p6.64-double-missing-valid", d, 7,
                       "DataField \"x\": Values 1 and 2 name value \"-999\" twice, as missing and as valid (written "
                       "\"-999\" and \"-999.0\")" +
                           basis);
      }
      {
        const std::string d = doc("double", "continuous", value("0", "") + value("-0", "invalid"));
        expect("p6.64-double-zero", rule, d, {"E-KEY-DUPLICATE"});
        engine_message("p6.64-double-zero", d, 7,
                       "DataField \"x\": Values 1 and 2 name value \"0\" twice, as valid and as invalid (written \"0\" "
                       "and \"-0\")" +
                           basis);
      }
      {
        const std::string d = doc("double", "continuous", value("NaN", "invalid") + value(" NaN ", "missing"));
        expect("p6.64-double-nan", rule, d, {"E-KEY-DUPLICATE"});
        engine_message("p6.64-double-nan", d, 7,
                       "DataField \"x\": Values 1 and 2 name value \"NaN\" twice, as invalid and as missing (written "
                       "\"NaN\" and \" NaN \")" +
                           basis);
      }
      {
        // "?" is no double: the invalid one is W-VALUE-NOT-OF-TYPE (P6.15),
        // and one text under two properties.
        const std::string d = doc("double", "continuous", value("?", "invalid") + value("?", "missing"));
        expect("p6.64-double-text", rule, d, {"W-VALUE-NOT-OF-TYPE", "E-KEY-DUPLICATE"});
        engine_message("p6.64-double-text", d, 7,
                       "DataField \"x\": Values 1 and 2 name value \"?\" twice, as invalid and as missing" + basis);
      }
      {
        const std::string d = doc("float", "continuous", value("0.1", "") + value("0.100000001", "invalid"));
        expect("p6.64-float", rule, d, {"E-KEY-DUPLICATE"});
        engine_message("p6.64-float", d, 7,
                       "DataField \"x\": Values 1 and 2 name value \"0.1\" twice, as valid and as invalid (written "
                       "\"0.1\" and \"0.100000001\")" +
                           basis);
      }
      {
        const std::string d =
            doc("boolean", "categorical", value("true", "") + value("false", "") + value("1", "invalid"));
        expect("p6.64-boolean", rule, d, {"E-KEY-DUPLICATE"});
        engine_message("p6.64-boolean", d, 8,
                       "DataField \"x\": Values 1 and 3 name value \"true\" twice, as valid and as invalid (written "
                       "\"true\" and \"1\")" +
                           basis);
      }
      {
        const std::string d = doc("integer", "continuous", value("4", "") + value("4.0", "invalid"));
        expect("p6.64-integer", rule, d, {"W-TEXT-WIDENED", "E-KEY-DUPLICATE"});
        engine_message("p6.64-integer", d, 7,
                       "DataField \"x\": Values 1 and 2 name value \"4\" twice, as valid and as invalid (written "
                       "\"4\" and \"4.0\")" +
                           basis);
      }
      {
        // Two conflicts: the first pair only, as the engine stops there.
        const std::string d = doc("string", "categorical",
                                  value("b", "") + value("b", "invalid") + value("a", "") + value("a", "missing"));
        expect("p6.64-first-pair-only", rule, d, {"E-KEY-DUPLICATE"});
        engine_message("p6.64-first-pair-only", d, 7,
                       "DataField \"x\": Values 1 and 2 name value \"b\" twice, as valid and as invalid" + basis);
      }
      // Two values; one property twice.
      expect("p6.64-string-two-texts", rule,
             doc("string", "categorical", value("a", "") + value("a ", "invalid") + value("1", "") +
                                              value("1.0", "missing")),
             {"W-CATEGORY-TRAILING-BLANKS"});
      expect("p6.64-float-two", rule, doc("float", "continuous", value("0.1", "") + value("0.1000001", "invalid")), {});
      expect("p6.64-same-property", rule,
             doc("double", "continuous", value("1", "") + value("1.0", "") + value("-999", "missing") +
                                             value("-999.0", "missing")),
             {});
    }
    // ---- Design item P6.65 (decision (30a)): one place per value in an
    // ordinal field's order. A value listed twice among the valid Values is
    // the engine's E-KEY-DUPLICATE, reported by its rule and message
    // (bind::OnePlacePerValue, bind::ordinal_order_repeat) at the later
    // Value: a DataField of optype ordinal at its declaration
    // (Binder::report_ordinal_places), another declaration read as ordinal
    // where an ordering builds its order (report_ordinal_order_repeat), once
    // per declaration (the engine's side: test/strict_parse.cc
    // ordinal_value_places).
    {
      const std::string rule =
          "DataDictionary.html: \"For ordinal fields, if a sequence of Value elements is given, the sequence defines "
          "the ascending order on the respective field\"; one place per value (P6.65, decision (30a))";
      const std::string basis =
          ", which keeps the first place and would lose the later one (DataDictionary.html: \"For ordinal fields, if "
          "a sequence of Value elements is given, the sequence defines the ascending order on the respective "
          "field\"; one place per value: P6.65, decision (30a))";
      const auto value = [](const std::string& text, const std::string& property = "") {
        return "\n<Value value=\"" + text + "\"" + (property.empty() ? "" : " property=\"" + property + "\"") + "/>";
      };
      const auto doc = [](const std::string& type, const std::string& optype, const std::string& values) {
        return pmml(field("x", type, optype, values + "\n") + field("i", "integer") +
                        field("s", "string", "categorical") + field("b", "boolean", "categorical") +
                        field("y", "double") + field("c", "string", "categorical"),
                    regression(kMining));
      };
      const auto twice = [&](const std::string& who, std::size_t i, std::size_t j, const std::string& first,
                             const std::string& second) {
        return who + ": Values " + std::to_string(i) + " and " + std::to_string(j) + " name value \"" + first +
               "\" twice in its ordinal order" +
               (first == second ? std::string() : " (written \"" + first + "\" and \"" + second + "\")") + basis;
      };
      // The DataField's own line is 5: its Values are on lines 6, 7, ...
      const struct {
        const char* name;
        const char* type;
        std::vector<std::string> values;
        std::uint32_t line;
        std::size_t i, j;
        const char *first, *second;
        std::vector<std::string> codes;
      } cases[] = {
          {"p6.65-string", "string", {"a", "b", "a"}, 8, 1, 3, "a", "a", {"E-KEY-DUPLICATE"}},
          {"p6.65-string-blank", "string", {"b ", "a", "b "}, 8, 1, 3, "b ", "b ", {"E-KEY-DUPLICATE"}},
          {"p6.65-integer", "integer", {"2", "1", "2.0"}, 8, 1, 3, "2", "2.0", {"W-TEXT-WIDENED", "E-KEY-DUPLICATE"}},
          {"p6.65-double-zero", "double", {"0", "1", "-0"}, 8, 1, 3, "0", "-0", {"E-KEY-DUPLICATE"}},
          {"p6.65-double-nan", "double", {"NaN", "1", " NaN "}, 8, 1, 3, "NaN", " NaN ", {"E-KEY-DUPLICATE"}},
          {"p6.65-float", "float", {"0.1", "0.100000001"}, 7, 1, 2, "0.1", "0.100000001", {"E-KEY-DUPLICATE"}},
          {"p6.65-boolean", "boolean", {"true", "false", "1"}, 8, 1, 3, "true", "1", {"E-KEY-DUPLICATE"}},
          {"p6.65-first-pair-only", "string", {"b", "b", "a", "a"}, 7, 1, 2, "b", "b", {"E-KEY-DUPLICATE"}},
      };
      for (const auto& c : cases) {
        std::string values;
        for (const auto& v : c.values) values += value(v);
        const std::string d = doc(c.type, "ordinal", values);
        expect(c.name, rule, d, c.codes);
        engine_message(c.name, d, c.line, twice("DataField \"x\"", c.i, c.j, c.first, c.second));
      }
      // Positions count every Value; an invalid or missing one takes no place.
      {
        const std::string d = doc("string", "ordinal",
                                  value("c") + value("?", "missing") + value("b") + value("z", "invalid") +
                                      value("b"));
        expect("p6.65-positions", rule, d, {"E-KEY-DUPLICATE"});
        engine_message("p6.65-positions", d, 10, twice("DataField \"x\"", 3, 5, "b", "b"));
      }
      // These load: two texts, two floats, an invalid or missing Value twice,
      // a non-ordinal field's repeat.
      expect("p6.65-two-texts", rule, doc("string", "ordinal", value("b") + value("a") + value("b ")), {});
      expect("p6.65-float-two", rule, doc("float", "ordinal", value("0.1") + value("0.1000001")), {});
      expect("p6.65-invalid-missing-twice", rule,
             doc("string", "ordinal",
                 value("b") + value("a") + value("z", "invalid") + value("z", "invalid") + value("?", "missing") +
                     value("?", "missing")),
             {});
      expect("p6.65-categorical", rule, doc("string", "categorical", value("b") + value("a") + value("b")), {});
      // A DataField a MiningField reads as ordinal: where an ordering builds
      // its order, once however many orderings use it; equality builds none.
      const std::string o_dict =
          kNum + field("o", "string", "categorical", value("b") + value("a") + value("b") + "\n");
      const std::string o_mining = kTree + mf("o", "optype=\"ordinal\"");
      const std::string gt = "<SimplePredicate field=\"o\" operator=\"greaterThan\" value=\"a\"/>";
      {
        // Lines: kNum's DataFields are 5-10, o 11, its Values 12-14.
        const std::string d = pmml(o_dict, tree(o_mining, gt));
        expect("p6.65-mining-ordinal", rule, d, {"E-KEY-DUPLICATE"});
        engine_message("p6.65-mining-ordinal", d, 14,
                       twice("DataField \"o\", which TreeModel \"t\" reads as ordinal", 1, 3, "b", "b"));
        expect("p6.65-mining-ordinal-once", rule,
               pmml(o_dict, tree(o_mining, "<CompoundPredicate booleanOperator=\"and\">" + gt + gt +
                                               "</CompoundPredicate>")),
               {"E-KEY-DUPLICATE"});
      }
      // An ordinal DataField's repeat is its declaration's error only, not
      // again where an ordering builds the order.
      expect("p6.65-ordinal-and-ordering", rule,
             pmml(kNum + field("o", "string", "ordinal", value("b") + value("a") + value("b") + "\n"),
                  tree(kTree + mf("o"), gt)),
             {"E-KEY-DUPLICATE"});
      {
        // A segment's MiningField without optype reads its parent's: the
        // model named is the one whose MiningField writes optype="ordinal".
        const std::string seg = "<MiningModel modelName=\"mm\" functionName=\"classification\">\n<MiningSchema>" +
                                o_mining + "<MiningField name=\"c\" usageType=\"target\"/></MiningSchema>\n" +
                                "<Segmentation multipleModelMethod=\"selectFirst\"><Segment id=\"s1\"><True/>\n" +
                                tree(kTree + mf("o"), gt) + "</Segment></Segmentation>\n</MiningModel>\n";
        const std::string d = pmml(o_dict, seg);
        expect("p6.65-segment-inherits", rule, d, {"E-KEY-DUPLICATE"});
        engine_message("p6.65-segment-inherits", d, 14,
                       twice("DataField \"o\", which MiningModel \"mm\" reads as ordinal", 1, 3, "b", "b"));
      }
      expect("p6.65-mining-ordinal-equal", rule,
             pmml(o_dict, tree(o_mining, "<SimplePredicate field=\"o\" operator=\"equal\" value=\"a\"/>")), {});
      {
        // An ordinal DerivedField's Values, ordered by an Apply.
        const std::string k = "<DerivedField name=\"k\" optype=\"ordinal\" dataType=\"string\">" + value("b") +
                              value("a") + value("b") + "\n" + ref("s") + "</DerivedField>\n";
        const std::string g =
            derived("g", "boolean", call("greaterThan", ref("k") + constant("a", "string")), "categorical");
        const std::string d = pmml(kNum, regression(kMining, lt(k + g)));
        expect("p6.65-derived-ordinal", rule, d, {"E-KEY-DUPLICATE"});
        const std::size_t at = d.find("<Value value=\"b\"/>\n<FieldRef");
        engine_message("p6.65-derived-ordinal", d,
                       static_cast<std::uint32_t>(1 + std::count(d.begin(), d.begin() + at, '\n')),
                       twice("DerivedField \"k\"", 1, 3, "b", "b"));
        expect("p6.65-derived-ordinal-unused", rule, pmml(kNum, regression(kMining, lt(k))), {});
      }
    }
    // ---- Design item P6.66 (decision (31b); B119, B120, B121, B145, B146):
    // the nodes a NeuralNetwork's Cons and NeuralOutputs name. The engine's
    // load errors (NeuralNetworkModel::read_topology) are reported by their
    // rule and message (bind::neural_topology, Binder::report_neural_topology)
    // at the element they name; the engine's side and the scores:
    // test/strict_parse.cc neural_network_layers.
    {
      const std::string rule =
          "NeuralNetwork.html: \"The neuron identified by from may be part of any layer\"; \"an output neuron is "
          "defined by a Neuron\"; NN-NEURON-IDs unique (P6.66)";
      // Each Neuron on its own line; h1, h2 in layer 1 over i1, i2.
      const auto net = [](const std::string& layers, const std::string& output) {
        return pmml(field("x1", "double") + field("x2", "double") + field("y", "double"),
                    "<NeuralNetwork functionName=\"regression\" activationFunction=\"identity\">\n<MiningSchema>" +
                        mf("x1") + mf("x2") + mf("y", "usageType=\"target\"") +
                        "</MiningSchema>\n<NeuralInputs>\n<NeuralInput id=\"i1\"><DerivedField optype=\"continuous\" "
                        "dataType=\"double\"><FieldRef field=\"x1\"/></DerivedField></NeuralInput>\n"
                        "<NeuralInput id=\"i2\"><DerivedField optype=\"continuous\" dataType=\"double\"><FieldRef "
                        "field=\"x2\"/></DerivedField></NeuralInput>\n</NeuralInputs>\n" +
                        layers + "<NeuralOutputs>\n<NeuralOutput outputNeuron=\"" + output +
                        "\"><DerivedField optype=\"continuous\" dataType=\"double\"><FieldRef "
                        "field=\"y\"/></DerivedField></NeuralOutput>\n</NeuralOutputs>\n</NeuralNetwork>\n");
      };
      const auto neuron = [](const std::string& id, const std::vector<std::pair<std::string, std::string>>& cons) {
        std::string n = "<Neuron id=\"" + id + "\" bias=\"0\">";
        for (const auto& [from, weight] : cons) n += "<Con from=\"" + from + "\" weight=\"" + weight + "\"/>";
        return n + "</Neuron>\n";
      };
      const auto layer = [](const std::string& neurons) { return "<NeuralLayer>\n" + neurons + "</NeuralLayer>\n"; };
      const auto line_of = [](const std::string& d, const std::string& needle) {
        return static_cast<std::uint32_t>(1 + std::count(d.begin(), d.begin() + d.find(needle), '\n'));
      };
      const std::string l1 = layer(neuron("h1", {{"i1", "2"}}) + neuron("h2", {{"i2", "-1"}}));
      const std::string recurrent =
          ": a recurrent connection, whose activation a record does not have when the neuron is computed "
          "(NeuralNetwork.html: \"All output activations for neurons in some layer L are evaluated before computation "
          "proceeds to the next layer L+1. Note that this allows for recurrent networks where outputs of neurons in "
          "layer L+i can be used as input in layer L where L+i > L. The model does not define a specific evaluation "
          "order for neurons within a layer\"; P6.66, B119)";
      const std::string ids =
          " (NeuralNetwork.html: \"NN-NEURON-IDs of all nodes must be unique across the combined set of NeuralInput "
          "and Neuron nodes\"; one node per id: P6.66, B146)";
      const std::string refer = "(NeuralNetwork.html: \"The from attributes of connections and NeuralOutputs refer "
                                "to these identifiers\"; P6.66, ";
      const struct {
        const char* name;
        std::string doc;
        std::string at;  // the text of the element's line
        const char* code;
        std::string message;
      } errors[] = {
          {"p6.66-con-unknown", net(l1 + layer(neuron("o", {{"h1", "1"}, {"zz", "5"}})), "o"), "<Neuron id=\"o\"",
           "E-NEURON-REF-UNKNOWN",
           "NeuralNetwork: Con 2 of Neuron \"o\" (Neuron 1 of NeuralLayer 2), from \"zz\", names no NeuralInput or "
           "Neuron of the model " + refer + "B119)"},
          {"p6.66-con-own-layer", net(l1 + layer(neuron("g", {{"h1", "1"}}) + neuron("o", {{"g", "2"}})), "o"),
           "<Neuron id=\"o\"", "E-NEURON-REF-INVALID",
           "NeuralNetwork: Con 1 of Neuron \"o\" (Neuron 2 of NeuralLayer 2), from \"g\", names Neuron 1 of "
           "NeuralLayer 2, of its own layer" + recurrent},
          {"p6.66-con-self", net(l1 + layer(neuron("o", {{"o", "1"}})), "o"), "<Neuron id=\"o\"",
           "E-NEURON-REF-INVALID",
           "NeuralNetwork: Con 1 of Neuron \"o\" (Neuron 1 of NeuralLayer 2), from \"o\", names Neuron 1 of "
           "NeuralLayer 2, of its own layer" + recurrent},
          {"p6.66-con-later-layer", net(layer(neuron("h1", {{"i1", "2"}, {"o", "1"}})) + layer(neuron("o", {{"h1", "1"}})), "o"),
           "<Neuron id=\"h1\"", "E-NEURON-REF-INVALID",
           "NeuralNetwork: Con 2 of Neuron \"h1\" (Neuron 1 of NeuralLayer 1), from \"o\", names Neuron 1 of "
           "NeuralLayer 2, of a later layer" + recurrent},
          {"p6.66-con-twice", net(l1 + layer(neuron("o", {{"h1", "1"}, {"h2", "2"}, {"h1", "3"}})), "o"),
           "<Neuron id=\"o\"", "E-KEY-DUPLICATE",
           "NeuralNetwork: Cons 1 and 3 of Neuron \"o\" (Neuron 1 of NeuralLayer 2) both come from \"h1\", two "
           "weights of one connection (NeuralNetwork.html: \"Given a fixed neuron j, and Wi representing the weight "
           "on the connection from neuron i\"; one weight per connection: P6.66, B145)"},
          {"p6.66-id-twice-in-layer", net(layer(neuron("h1", {{"i1", "2"}}) + neuron("h1", {{"i2", "1"}})) + layer(neuron("o", {{"h1", "1"}})), "o"),
           "<Neuron id=\"h1\" bias=\"0\"><Con from=\"i2\"", "E-KEY-DUPLICATE",
           "NeuralNetwork: Neuron 1 of NeuralLayer 1 and Neuron 2 of NeuralLayer 1 have one id \"h1\"" + ids},
          {"p6.66-id-twice-in-layers", net(l1 + layer(neuron("h2", {{"h1", "1"}})), "h1"),
           "<Neuron id=\"h2\" bias=\"0\"><Con from=\"h1\"", "E-KEY-DUPLICATE",
           "NeuralNetwork: Neuron 2 of NeuralLayer 1 and Neuron 1 of NeuralLayer 2 have one id \"h2\"" + ids},
          {"p6.66-id-of-input", net(layer(neuron("i1", {{"i2", "2"}})) + layer(neuron("o", {{"i1", "1"}})), "o"),
           "<Neuron id=\"i1\"", "E-KEY-DUPLICATE",
           "NeuralNetwork: NeuralInput 1 and Neuron 1 of NeuralLayer 1 have one id \"i1\"" + ids},
          {"p6.66-output-unknown", net(l1, "zz"), "<NeuralOutput ", "E-NEURON-REF-UNKNOWN",
           "NeuralNetwork: NeuralOutput 1's outputNeuron \"zz\" names no Neuron of the model " + refer + "B120)"},
          {"p6.66-output-input", net(l1, "i2"), "<NeuralOutput ", "E-NEURON-REF-INVALID",
           "NeuralNetwork: NeuralOutput 1's outputNeuron \"i2\" names NeuralInput 2, not a Neuron (NeuralNetwork.html: "
           "\"While the activation of an input neuron is defined by the value of the corresponding input field, the "
           "activation of an output neuron is computed by the activation function. Therefore, an output neuron is "
           "defined by a Neuron\"; P6.66, B120)"},
      };
      for (const auto& e : errors) {
        expect(e.name, rule, e.doc, {e.code});
        engine_message(e.name, e.doc, line_of(e.doc, e.at), e.message, e.code);
      }
      // These load: a Con from an input or a layer before the previous one,
      // an output neuron of a hidden layer.
      expect("p6.66-skip-input", rule, net(l1 + layer(neuron("o", {{"h1", "1"}, {"i2", "1"}})), "o"), {});
      expect("p6.66-skip-layer", rule,
             net(l1 + layer(neuron("g", {{"h1", "1"}})) + layer(neuron("o", {{"g", "1"}, {"h2", "1"}})), "o"), {});
      expect("p6.66-output-hidden", rule, net(l1 + layer(neuron("o", {{"h1", "1"}})), "h2"), {});
      // B121: a classification output of a field that is no target is left
      // out (W-NEURAL-OUTPUT-UNUSED), also when its value is a class of y
      // (before P6.66 a silent second entry of class b); with every output
      // left out the target has none (W-NEURAL-TARGET-NO-OUTPUT).
      const auto cls = [](const std::string& outputs) {
        return pmml(field("x", "double") + field("y", "string", "categorical", "<Value value=\"a\"/><Value value=\"b\"/>"),
                    "<NeuralNetwork functionName=\"classification\" activationFunction=\"identity\">\n<MiningSchema>" +
                        mf("x") + mf("y", "usageType=\"target\"") +
                        "</MiningSchema>\n<NeuralInputs><NeuralInput id=\"0\"><DerivedField optype=\"continuous\" "
                        "dataType=\"double\"><FieldRef field=\"x\"/></DerivedField></NeuralInput></NeuralInputs>\n"
                        "<NeuralLayer><Neuron id=\"1\" bias=\"0\"><Con from=\"0\" weight=\"1\"/></Neuron>"
                        "<Neuron id=\"2\" bias=\"0\"><Con from=\"0\" weight=\"-1\"/></Neuron>"
                        "<Neuron id=\"3\" bias=\"0\"><Con from=\"0\" weight=\"2\"/></Neuron></NeuralLayer>\n"
                        "<NeuralOutputs>\n" + outputs + "</NeuralOutputs>\n</NeuralNetwork>\n");
      };
      const auto nd = [](const char* neuron, const char* f, const char* v) {
        return std::string("<NeuralOutput outputNeuron=\"") + neuron +
               "\"><DerivedField optype=\"categorical\" dataType=\"string\"><NormDiscrete field=\"" + f +
               "\" value=\"" + v + "\"/></DerivedField></NeuralOutput>\n";
      };
      const std::string unused_rule = "NeuralNetwork.html: outputs of \"the corresponding target fields\" (P6.66, B121)";
      {
        const std::string d = cls(nd("1", "y", "a") + nd("2", "y", "b") + nd("3", "x", "b"));
        // The binder's typing reads value b against the double input x too.
        expect("p6.66-output-not-target", unused_rule, d, {"E-VALUE-MALFORMED", "W-NEURAL-OUTPUT-UNUSED"});
        engine_message("p6.66-output-not-target-message", d, line_of(d, "<NeuralOutput outputNeuron=\"3\""),
                       "outputNeuron \"3\" normalizes field \"x\", which is no target of the model: its "
                       "value is no class of any target, and the output is left out of the prediction "
                       "(NeuralNetwork.html: \"the computed activation of the output neurons is compared with the "
                       "normalized values of the corresponding target fields\"; P6.66, B121, D95)",
                       "W-NEURAL-OUTPUT-UNUSED");
      }
      expect("p6.66-output-unknown-field", unused_rule, cls(nd("1", "y", "a") + nd("2", "y", "b") + nd("3", "zz", "c")),
             {"E-SCOPE-UNRESOLVED", "W-NEURAL-OUTPUT-UNUSED"});
      expect("p6.66-output-none-target", unused_rule, cls(nd("1", "x", "a") + nd("2", "x", "b")),
             {"E-VALUE-MALFORMED", "E-VALUE-MALFORMED", "W-NEURAL-OUTPUT-UNUSED", "W-NEURAL-OUTPUT-UNUSED",
              "W-NEURAL-TARGET-NO-OUTPUT"});
      // P6.67 (32b, B148): a NormContinuous or FieldRef output of a field
      // that is no target is left out too (before P6.67 a class named "y").
      const std::string fr3 =
          "<NeuralOutput outputNeuron=\"3\"><DerivedField optype=\"continuous\" dataType=\"double\"><FieldRef "
          "field=\"x\"/></DerivedField></NeuralOutput>\n";
      expect("p6.67-classification-fieldref-input", unused_rule, cls(fr3 + nd("1", "y", "a") + nd("2", "y", "b")),
             {"W-NEURAL-OUTPUT-UNUSED"});
      {
        // P6.68 (decision (33a), D118 amended): a NormDiscrete of an alias d
        // of y is a class of y (before P6.68 left out with
        // W-NEURAL-OUTPUT-UNUSED); beside y's own output of that class it
        // names it twice, the engine's E-KEY-DUPLICATE (P6.39, decision
        // (14w)); a NormDiscrete of an alias of x is left out.
        const auto aliased = [&](const char* of, const std::string& outputs) {
          std::string d = cls(outputs);
          d.replace(d.find("<NeuralInputs>"), 0,
                    std::string("<LocalTransformations><DerivedField name=\"d\" optype=\"categorical\" "
                                "dataType=\"string\"><FieldRef field=\"") +
                        of + "\"/></DerivedField></LocalTransformations>\n");
          return d;
        };
        const std::string p68 = "NeuralNetwork.html: \"the corresponding target fields\" (P6.68, D118)";
        expect("p6.68-classification-norm-of-alias", p68, aliased("y", nd("1", "d", "a") + nd("2", "y", "b")), {});
        const std::string twice = aliased("y", nd("1", "d", "a") + nd("2", "y", "a"));
        expect("p6.68-classification-norm-of-alias-twice", p68, twice, {"E-KEY-DUPLICATE"});
        engine_message("p6.68-classification-norm-of-alias-twice-message", twice,
                       line_of(twice, "<NeuralOutput outputNeuron=\"2\""),
                       "NeuralNetwork: NeuralOutputs of field \"y\" 1 and 2 name class \"a\" twice (NeuralNetwork.html: "
                       "\"the scoring procedure must apply the inverse of the normalization in order to map the neuron "
                       "activation to a value in the original domain\", and the inverse of two NormDiscrete outputs of "
                       "one value of one target field maps two activations onto one class; one entry per class: P6.39, "
                       "D84)");
        const std::string of_x = aliased("x", nd("1", "d", "a") + nd("2", "y", "b"));
        expect("p6.68-classification-norm-of-alias-input", p68, of_x, {"W-NEURAL-OUTPUT-UNUSED"});
        engine_message("p6.68-classification-norm-of-alias-input-message", of_x,
                       line_of(of_x, "<NeuralOutput outputNeuron=\"1\""),
                       "outputNeuron \"1\" normalizes field \"d\", a DerivedField of field \"x\", which is no target "
                       "of the model: its value is no class of any target, and the output is left out of the prediction "
                       "(NeuralNetwork.html: \"the computed activation of the output neurons is compared with the "
                       "normalized values of the corresponding target fields\"; P6.66, B121, D95)",
                       "W-NEURAL-OUTPUT-UNUSED");
      }
      // A topology error comes first: the engine stops at it, before the
      // NeuralOutputs' classes (here y's class a twice).
      expect("p6.66-topology-first", unused_rule, cls(nd("1", "y", "a") + nd("9", "y", "a")), {"E-NEURON-REF-UNKNOWN"});
      {
        // P6.69 (decision (34b), B151): a NormContinuous an output is
        // denormalized by whose norm values rise and fall (or hold a NaN) has
        // no inverse, the engine's E-NEURAL-NORM-NOT-MONOTONE
        // (neural_norm_not_monotone); descending ones load.
        const auto reg = [](const std::string& output, const std::string& transformations = "") {
          return pmml(field("x", "double") + field("y", "double"),
                      transformations + "<NeuralNetwork functionName=\"regression\" activationFunction=\"identity\">\n<MiningSchema>" +
                          mf("x") + mf("y", "usageType=\"target\"") +
                          "</MiningSchema>\n<NeuralInputs><NeuralInput id=\"0\"><DerivedField optype=\"continuous\" "
                          "dataType=\"double\"><FieldRef field=\"x\"/></DerivedField></NeuralInput></NeuralInputs>\n"
                          "<NeuralLayer><Neuron id=\"1\" bias=\"0\"><Con from=\"0\" weight=\"1\"/></Neuron></NeuralLayer>\n"
                          "<NeuralOutputs>\n<NeuralOutput outputNeuron=\"1\"><DerivedField optype=\"continuous\" "
                          "dataType=\"double\">" + output + "</DerivedField></NeuralOutput>\n</NeuralOutputs>\n</NeuralNetwork>\n");
        };
        const auto nc = [](const char* f, const char* n1, const char* n2, const char* n3) {
          return std::string("<NormContinuous field=\"") + f + "\"><LinearNorm orig=\"0\" norm=\"" + n1 +
                 "\"/><LinearNorm orig=\"20\" norm=\"" + n2 + "\"/><LinearNorm orig=\"30\" norm=\"" + n3 +
                 "\"/></NormContinuous>";
        };
        const std::string p69 = "NeuralNetwork.html: \"apply the inverse of the normalization\" (P6.69, B151)";
        expect("p6.69-norm-descending", p69, reg(nc("y", "2", "1", "0")), {});
        expect("p6.69-norm-descending-chain", p69,
               reg("<FieldRef field=\"d\"/>", td(derived("d", "double", nc("y", "2", "1", "0")))), {});
        const std::string rises = reg(nc("y", "0", "2", "1"));
        expect("p6.69-norm-not-monotone", p69, rises, {"E-NEURAL-NORM-NOT-MONOTONE"});
        engine_message("p6.69-norm-not-monotone-message", rises, line_of(rises, "<NormContinuous"),
                       "NeuralNetwork: outputNeuron \"1\" is denormalized by the inverse of the NormContinuous of "
                       "field \"y\", whose LinearNorm norm values (0, 2, 1) neither ascend nor descend: two of its "
                       "segments map onto one activation, so its inverse is no function (NeuralNetwork.html: \"the "
                       "scoring procedure must apply the inverse of the normalization in order to map the neuron "
                       "activation to a value in the original domain\"; P6.69, B151)",
                       "E-NEURAL-NORM-NOT-MONOTONE");
        const std::string chain = reg("<FieldRef field=\"d\"/>", td(derived("d", "double", nc("y", "0", "2", "1"))));
        expect("p6.69-norm-not-monotone-chain", p69, chain, {"E-NEURAL-NORM-NOT-MONOTONE"});
        expect("p6.69-norm-not-monotone-second", p69,
               reg("<NormContinuous field=\"d\"><LinearNorm orig=\"0\" norm=\"0\"/><LinearNorm orig=\"1\" "
                   "norm=\"1\"/></NormContinuous>",
                   td(derived("d", "double", nc("y", "0", "2", "1")))),
               {"E-NEURAL-NORM-NOT-MONOTONE"});
        expect("p6.69-norm-nan", p69, reg(nc("y", "0", "NaN", "2")), {"E-NEURAL-NORM-NOT-MONOTONE"});
        // Of an input: the output is left out, no inverse is taken.
        expect("p6.69-norm-not-monotone-unused", p69, reg(nc("x", "0", "2", "1")),
               {"W-NEURAL-OUTPUT-UNUSED", "W-NEURAL-TARGET-NO-OUTPUT"});
      }
      {
        // P6.72 (decision (35d), B116): a classification MiningModel with
        // median is the engine's E-CLASSIFICATION-MEDIAN
        // (classification_median_refused), at the Segmentation's line;
        // regression's median, classification's average and a nested
        // MiningModel's own method are read by their own Segmentation.
        const auto seg = [](const char* function) {
          return std::string("<Segment><True/><RegressionModel functionName=\"") + function +
                 "\"><MiningSchema>" + mf("x") + mf("y", "usageType=\"target\"") +
                 "</MiningSchema><RegressionTable intercept=\"0\" targetCategory=\"a\"/>"
                 "<RegressionTable intercept=\"0\" targetCategory=\"b\"/></RegressionModel></Segment>\n";
        };
        const auto mining = [&](const char* function, const char* method, const std::string& segments,
                                const std::string& attributes = "") {
          return "<MiningModel functionName=\"" + std::string(function) + "\"" + attributes + ">\n<MiningSchema>" +
                 mf("x") + mf("y", "usageType=\"target\"") + "</MiningSchema>\n<Segmentation multipleModelMethod=\"" +
                 method + "\">\n" + segments + "</Segmentation>\n</MiningModel>\n";
        };
        const std::string classes =
            field("x", "double") + field("y", "string", "categorical", "<Value value=\"a\"/><Value value=\"b\"/>");
        const std::string p72 =
            "MultipleModels.html: median \"applied to the predicted probabilities of target categories\" (P6.72, B116)";
        const std::string median =
            pmml(classes, mining("classification", "median", seg("classification") + seg("classification"),
                                 " modelName=\"med\""));
        expect("p6.72-classification-median", p72, median, {"E-CLASSIFICATION-MEDIAN"});
        engine_message("p6.72-classification-median-message", median, line_of(median, "<Segmentation"),
                       "MiningModel \"med\": multipleModelMethod=\"median\" under functionName=\"classification\" is "
                       "not implemented: cPMML has no median of the segments' predicted probabilities, and a median "
                       "of their predicted classes is not the spec's method (MultipleModels.html: \"average, "
                       "weightedAverage, median, weightedMedian, and max are applied to the predicted probabilities "
                       "of target categories in each of the models used for the case, then the winning category is "
                       "selected based on the highest combined probability\"; P6.72, B116)",
                       "E-CLASSIFICATION-MEDIAN");
        const std::string inner = "<Segment><True/>" +
                                  mining("classification", "median", seg("classification"), " modelName=\"inner\"") +
                                  "</Segment>\n";
        const std::string nested = pmml(classes, mining("classification", "selectFirst", inner));
        expect("p6.72-classification-median-nested", p72, nested, {"E-CLASSIFICATION-MEDIAN"});
        engine_message("p6.72-classification-median-nested-message", nested,
                       line_of(nested, "<Segmentation multipleModelMethod=\"median\""),
                       "MiningModel \"inner\": multipleModelMethod=\"median\" under functionName=\"classification\" "
                       "is not implemented: cPMML has no median of the segments' predicted probabilities, and a "
                       "median of their predicted classes is not the spec's method (MultipleModels.html: \"average, "
                       "weightedAverage, median, weightedMedian, and max are applied to the predicted probabilities "
                       "of target categories in each of the models used for the case, then the winning category is "
                       "selected based on the highest combined probability\"; P6.72, B116)",
                       "E-CLASSIFICATION-MEDIAN");
        expect("p6.72-classification-average", p72,
               pmml(classes, mining("classification", "average", seg("classification") + seg("classification"))), {});
        expect("p6.72-classification-median-inside-average", p72,
               pmml(classes, mining("classification", "median", "<Segment><True/>" +
                                                                    mining("classification", "average",
                                                                           seg("classification")) +
                                                                    "</Segment>\n")),
               {"E-CLASSIFICATION-MEDIAN"});
        expect("p6.72-regression-median", p72,
               pmml(field("x", "double") + field("y", "double"),
                    mining("regression", "median",
                           "<Segment><True/>" + regression(mf("x") + mf("y", "usageType=\"target\"")) + "</Segment>\n")),
               {});
      }
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="categorical" dataType="string"></DataField>
<DataField name="z" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="string"></DataField>
)P", R"P(<NaiveBayesModel functionName="classification" threshold="0.001"><MiningSchema><MiningField name="x"/><MiningField name="z"/><MiningField name="c" usageType="target"/></MiningSchema>
<BayesInputs>
<BayesInput fieldName="x"><PairCounts value="u"><TargetValueCounts><TargetValueCount value="a" count="1"/><TargetValueCount value="b" count="2"/></TargetValueCounts></PairCounts>
<PairCounts value="v"><TargetValueCounts><TargetValueCount value="a" count="1"/><TargetValueCount value="b" count="2"/></TargetValueCounts></PairCounts></BayesInput>
</BayesInputs>
<BayesOutput fieldName="c"><TargetValueCounts><TargetValueCount value="a" count="1"/><TargetValueCount value="b" count="2"/><TargetValueCount value="a" count="3"/></TargetValueCounts></BayesOutput>
</NaiveBayesModel>
)P");
      expect("engine-entry-nb-output-twice", rule, doc, {"E-KEY-DUPLICATE"});
      engine_message("engine-entry-nb-output-twice", doc, 14,
                     "NaiveBayesModel: the TargetValueCounts of the BayesOutput list class \"a\" twice (NaiveBayes.html: TargetValueCounts \"lists, for each value Ti of the target field, the number of occurrences of that target value in the training data, i.e. count[Ti]\", one count per class; P6.34, D80)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="categorical" dataType="string"></DataField>
<DataField name="z" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="string"></DataField>
)P", R"P(<NaiveBayesModel functionName="classification" threshold="0.001"><MiningSchema><MiningField name="x"/><MiningField name="z"/><MiningField name="c" usageType="target"/></MiningSchema>
<BayesInputs>
<BayesInput fieldName="x"><PairCounts value="u"><TargetValueCounts><TargetValueCount value="a" count="1"/><TargetValueCount value="b" count="2"/></TargetValueCounts></PairCounts>
<PairCounts value="v"><TargetValueCounts><TargetValueCount value="a" count="1"/><TargetValueCount value="b" count="2"/></TargetValueCounts></PairCounts></BayesInput>
</BayesInputs>
<BayesOutput fieldName="c"><TargetValueCounts><TargetValueCount value="a" count="1"/><TargetValueCount value="a " count="2"/></TargetValueCounts></BayesOutput>
</NaiveBayesModel>
)P");
      expect("engine-entry-nb-output-merged", rule, doc, {"E-KEY-DUPLICATE", "W-CATEGORY-TRAILING-BLANKS"});
      engine_message("engine-entry-nb-output-merged", doc, 14,
                     "TargetValueCount \"a \" and \"a\" of the TargetValueCounts of the BayesOutput are one class of the categorical string target once read without their trailing blanks (DataDictionary.html: \"Trailing blanks in categorical input values are not significant\"; Transformations.html: \"it is an error if the table entries used for matching are not unique\"; P6.28, D69)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="categorical" dataType="string"></DataField>
<DataField name="z" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="integer"></DataField>
)P", R"P(<NaiveBayesModel functionName="classification" threshold="0.001"><MiningSchema><MiningField name="x"/><MiningField name="z"/><MiningField name="c" usageType="target"/></MiningSchema>
<BayesInputs>
<BayesInput fieldName="x"><PairCounts value="u"><TargetValueCounts><TargetValueCount value="1" count="1"/><TargetValueCount value="2" count="2"/></TargetValueCounts></PairCounts>
<PairCounts value="v"><TargetValueCounts><TargetValueCount value="1" count="1"/><TargetValueCount value="2" count="2"/></TargetValueCounts></PairCounts></BayesInput>
</BayesInputs>
<BayesOutput fieldName="c"><TargetValueCounts><TargetValueCount value="1" count="1"/><TargetValueCount value="1.0" count="2"/></TargetValueCounts></BayesOutput>
</NaiveBayesModel>
)P");
      expect("engine-entry-nb-output-int-k1", rule, doc, {"E-KEY-DUPLICATE", "W-TEXT-WIDENED"});
      engine_message("engine-entry-nb-output-int-k1", doc, 14,
                     "NaiveBayesModel: the TargetValueCounts of the BayesOutput list class \"1.0\" twice (written \"1\" and \"1.0\") (NaiveBayes.html: TargetValueCounts \"lists, for each value Ti of the target field, the number of occurrences of that target value in the training data, i.e. count[Ti]\", one count per class; P6.34, D80)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="categorical" dataType="string"></DataField>
<DataField name="z" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="string"></DataField>
)P", R"P(<NaiveBayesModel functionName="classification" threshold="0.001"><MiningSchema><MiningField name="x"/><MiningField name="z"/><MiningField name="c" usageType="target"/></MiningSchema>
<BayesInputs>
<BayesInput fieldName="x"><PairCounts value="u"><TargetValueCounts><TargetValueCount value="a" count="1"/><TargetValueCount value="b" count="2"/></TargetValueCounts></PairCounts>
<PairCounts value="v"><TargetValueCounts><TargetValueCount value="a" count="1"/><TargetValueCount value="b" count="2"/></TargetValueCounts></PairCounts>
<PairCounts value="u"><TargetValueCounts><TargetValueCount value="a" count="1"/><TargetValueCount value="b" count="2"/></TargetValueCounts></PairCounts></BayesInput>
</BayesInputs>
<BayesOutput fieldName="c"><TargetValueCounts><TargetValueCount value="a" count="1"/><TargetValueCount value="b" count="2"/></TargetValueCounts></BayesOutput>
</NaiveBayesModel>
)P");
      expect("engine-entry-nb-pairs-value-twice", rule, doc, {"E-KEY-DUPLICATE"});
      engine_message("engine-entry-nb-pairs-value-twice", doc, 13,
                     "NaiveBayesModel: BayesInput \"x\" has two PairCounts for value \"u\" (NaiveBayes.html: \"for each value Iij of that field, an element PairCounts lists, for each value Tk of the target field, the number of occurrences of that predictor value jointly with that target value\", one PairCounts per value; P6.34, D82)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="categorical" dataType="string"></DataField>
<DataField name="z" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="string"></DataField>
)P", R"P(<NaiveBayesModel functionName="classification" threshold="0.001"><MiningSchema><MiningField name="x"/><MiningField name="z"/><MiningField name="c" usageType="target"/></MiningSchema>
<BayesInputs>
<BayesInput fieldName="x"><PairCounts value="u"><TargetValueCounts><TargetValueCount value="a" count="1"/><TargetValueCount value="a" count="2"/></TargetValueCounts></PairCounts>
<PairCounts value="v"><TargetValueCounts><TargetValueCount value="a" count="1"/><TargetValueCount value="a" count="2"/></TargetValueCounts></PairCounts></BayesInput>
</BayesInputs>
<BayesOutput fieldName="c"><TargetValueCounts><TargetValueCount value="a" count="1"/><TargetValueCount value="b" count="2"/></TargetValueCounts></BayesOutput>
</NaiveBayesModel>
)P");
      expect("engine-entry-nb-pairs-class-twice", rule, doc, {"E-KEY-DUPLICATE", "E-KEY-DUPLICATE"});
      engine_message("engine-entry-nb-pairs-class-twice", doc, 11,
                     "NaiveBayesModel: BayesInput \"x\" PairCounts \"u\" lists class \"a\" twice (NaiveBayes.html: \"Within PairCounts, TargetValueCounts lists, for each target value, the count of the joint occurrences of that target value with a particular discrete input value\", one count per class; P6.34, D81)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="categorical" dataType="string"></DataField>
<DataField name="z" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="integer"></DataField>
)P", R"P(<NaiveBayesModel functionName="classification" threshold="0.001"><MiningSchema><MiningField name="x"/><MiningField name="z"/><MiningField name="c" usageType="target"/></MiningSchema>
<BayesInputs>
<BayesInput fieldName="x"><PairCounts value="u"><TargetValueCounts><TargetValueCount value="a" count="1"/><TargetValueCount value="b" count="2"/></TargetValueCounts></PairCounts></BayesInput>
<BayesInput fieldName="z"><TargetValueStats><TargetValueStat value="1"><GaussianDistribution mean="0" variance="1"/></TargetValueStat><TargetValueStat value="1.0"><GaussianDistribution mean="0" variance="1"/></TargetValueStat></TargetValueStats></BayesInput>
</BayesInputs>
<BayesOutput fieldName="c"><TargetValueCounts><TargetValueCount value="1" count="1"/><TargetValueCount value="2" count="2"/></TargetValueCounts></BayesOutput>
</NaiveBayesModel>
)P");
      expect("engine-entry-nb-stats-int-k1", rule, doc, {"E-KEY-DUPLICATE", "E-VALUE-MALFORMED", "E-VALUE-MALFORMED", "W-TEXT-WIDENED"});
      engine_message("engine-entry-nb-stats-int-k1", doc, 12,
                     "NaiveBayesModel: BayesInput \"z\" has two TargetValueStats for class \"1.0\" (written \"1\" and \"1.0\") (NaiveBayes.html: TargetValueStats \"lists for each value Tk of the target field, the statistical measures of the joint distribution\", one distribution per class; P6.31, D70)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="categorical" dataType="string"></DataField>
<DataField name="z" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="string"></DataField>
)P", R"P(<NaiveBayesModel functionName="classification" threshold="0.001"><MiningSchema><MiningField name="x"/><MiningField name="z"/><MiningField name="c" usageType="target"/></MiningSchema>
<BayesInputs>
<BayesInput fieldName="x"><PairCounts value="u"><TargetValueCounts><TargetValueCount value="a" count="1"/><TargetValueCount value="b" count="2"/></TargetValueCounts></PairCounts></BayesInput>
<BayesInput fieldName="z"><TargetValueStats><TargetValueStat value="a"><GaussianDistribution mean="0" variance="1"/></TargetValueStat><TargetValueStat value="a "><GaussianDistribution mean="0" variance="1"/></TargetValueStat></TargetValueStats></BayesInput>
</BayesInputs>
<BayesOutput fieldName="c"><TargetValueCounts><TargetValueCount value="a" count="1"/><TargetValueCount value="b" count="2"/></TargetValueCounts></BayesOutput>
</NaiveBayesModel>
)P");
      expect("engine-entry-nb-stats-merged", rule, doc, {"E-KEY-DUPLICATE", "W-CATEGORY-TRAILING-BLANKS"});
      engine_message("engine-entry-nb-stats-merged", doc, 12,
                     "TargetValueStat \"a \" and \"a\" of the TargetValueStats of a BayesInput are one class of the categorical string target once read without their trailing blanks (DataDictionary.html: \"Trailing blanks in categorical input values are not significant\"; Transformations.html: \"it is an error if the table entries used for matching are not unique\"; P6.28, D69)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="categorical" dataType="string"></DataField>
<DataField name="z" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="string"></DataField>
)P", R"P(<NaiveBayesModel functionName="classification" threshold="0.001"><MiningSchema><MiningField name="x"/><MiningField name="z"/><MiningField name="c" usageType="target"/></MiningSchema>
<BayesInputs>
<BayesInput fieldName="z"><DerivedField optype="continuous" dataType="integer"><FieldRef field="z"/></DerivedField><PairCounts value="1"><TargetValueCounts><TargetValueCount value="a" count="1"/><TargetValueCount value="b" count="2"/></TargetValueCounts></PairCounts>
<PairCounts value="1.0"><TargetValueCounts><TargetValueCount value="a" count="1"/><TargetValueCount value="b" count="2"/></TargetValueCounts></PairCounts></BayesInput>
</BayesInputs>
<BayesOutput fieldName="c"><TargetValueCounts><TargetValueCount value="a" count="1"/><TargetValueCount value="b" count="2"/></TargetValueCounts></BayesOutput>
</NaiveBayesModel>
)P");
      expect("engine-entry-nb-derived-int-k1", rule, doc, {"E-KEY-DUPLICATE", "W-BAYES-DERIVED", "W-CAST-NARROWING", "W-TEXT-WIDENED"});
      engine_message("engine-entry-nb-derived-int-k1", doc, 12,
                     "NaiveBayesModel: BayesInput \"z\" has two PairCounts for value \"1.0\" (written \"1\" and \"1.0\") (NaiveBayes.html: \"for each value Iij of that field, an element PairCounts lists, for each value Tk of the target field, the number of occurrences of that predictor value jointly with that target value\", one PairCounts per value; P6.34, D82)");
    }
    {
      const std::string doc = pmml(R"P(<DataField name="x" optype="categorical" dataType="string"></DataField>
<DataField name="z" optype="continuous" dataType="double"></DataField>
<DataField name="c" optype="categorical" dataType="string"></DataField>
)P", R"P(<NaiveBayesModel functionName="classification" threshold="0.001"><MiningSchema><MiningField name="x"/><MiningField name="z"/><MiningField name="c" usageType="target"/></MiningSchema>
<BayesInputs>
<BayesInput fieldName="x"><PairCounts value="u"><TargetValueCounts><TargetValueCount value="a" count="1"/><TargetValueCount value="b" count="2"/></TargetValueCounts></PairCounts>
<PairCounts value="u "><TargetValueCounts><TargetValueCount value="a" count="1"/><TargetValueCount value="b" count="2"/></TargetValueCounts></PairCounts></BayesInput>
</BayesInputs>
<BayesOutput fieldName="c"><TargetValueCounts><TargetValueCount value="a" count="1"/><TargetValueCount value="b" count="2"/></TargetValueCounts></BayesOutput>
</NaiveBayesModel>
)P");
      expect("engine-entry-nb-pairs-value-blank-kept-ok", rule, doc, {"W-CATEGORY-TRAILING-BLANKS"});
    }
  }

  // P6.48 (decision (19a), D94): the target an OutputField is about
  // (bind::output_field_target, the engine's too). Output.html: "If present,
  // the attribute targetField must refer either to a MiningField of usage
  // type target or a field described in Targets element"; "targetField is a
  // required attribute in case the model has multiple target fields".
  const std::string of_rule = "Output.html: targetField names the target the OutputField is about (P6.48, D94)";
  const auto out = [](const std::string& fields) { return "<Output>" + fields + "</Output>\n"; };
  const auto of = [](const std::string& name, const std::string& extra) {
    return "<OutputField name=\"" + name + "\" optype=\"continuous\" dataType=\"double\" " + extra + "/>";
  };
  expect("output-target-named-second", of_rule,
         pmml(kNum, regression(two_targets, out(of("pi", "targetField=\"i\"") + of("py", "targetField=\"y\"")))), {});
  expect("output-target-implicit-among-several", of_rule,
         pmml(kNum, regression(two_targets, out(of("p", "feature=\"predictedValue\"")))),
         {"W-OUTPUT-TARGET-IMPLICIT"});
  expect("output-target-implicit-residual", of_rule,
         pmml(kNum, regression(two_targets, out(of("r", "feature=\"residual\"")))), {"W-OUTPUT-TARGET-IMPLICIT"});
  expect("output-target-implicit-transformed", of_rule,
         pmml(kNum, regression(two_targets, "<Output><OutputField name=\"t\" optype=\"continuous\" dataType=\"double\" "
                                            "feature=\"transformedValue\"><FieldRef field=\"x\"/></OutputField>"
                                            "</Output>\n")),
         {});
  expect("output-target-implicit-one-target", of_rule,
         pmml(kNum, regression(kMining, out(of("p", "feature=\"predictedValue\"")))), {});
  expect("output-target-unpredicted", of_rule,
         pmml(kNum, regression(kMining, out(of("px", "targetField=\"x\"")) +
                                            "<Targets><Target field=\"x\" rescaleFactor=\"2\"/></Targets>\n")),
         {"W-OUTPUT-TARGET-UNPREDICTED", "W-TARGET-IGNORED"});
  expect("output-target-unpredicted-unlisted", of_rule,
         pmml(kNum, regression(mf("x") + mf("i", "usageType=\"target\""),
                               out(of("py", "targetField=\"y\"")) +
                                   "<Targets><Target field=\"y\" rescaleFactor=\"2\"/></Targets>\n")),
         {"W-OUTPUT-TARGET-UNPREDICTED", "W-SCOPE-IMPLICIT", "W-TARGET-IGNORED"});
  expect("output-target-described-applied", of_rule,
         pmml(kNum, regression(no_target, out(of("py", "targetField=\"y\"")) +
                                              "<Targets><Target field=\"y\" rescaleFactor=\"2\"/></Targets>\n")),
         {"W-SCOPE-IMPLICIT"});
  expect("output-target-input-not-described", of_rule,
         pmml(kNum, regression(kMining, out(of("px", "targetField=\"x\"")))), {"E-SCOPE-UNRESOLVED"});
  expect("output-target-unknown", of_rule, pmml(kNum, regression(kMining, out(of("pq", "targetField=\"q\"")))),
         {"E-SCOPE-UNRESOLVED"});

  // P6.46 (B118, B117; D95): a NeuralNetwork predicts every target
  // MiningField, each from the NeuralOutputs that decode it
  // (NeuralNetwork.html: "the computed activation of the output neurons is
  // compared with the normalized values of the corresponding target
  // fields"); a target none of whose outputs decodes it has no prediction
  // (W-NEURAL-TARGET-NO-OUTPUT); a target after the first whose decoding
  // would fail a load check the document never met before P6.46 is not
  // predicted (W-NEURAL-TARGET-UNEXPOSED).
  {
    const auto nn = [](const std::string& mining, const std::string& outputs, const std::string& targets = "") {
      return pmml(field("x", "double") + field("y", "double") + field("z", "double"),
                  "<NeuralNetwork functionName=\"regression\" activationFunction=\"identity\">\n<MiningSchema>" +
                      mining + "</MiningSchema>\n" + targets +
                      "<NeuralInputs><NeuralInput id=\"0\"><DerivedField optype=\"continuous\" "
                      "dataType=\"double\"><FieldRef field=\"x\"/></DerivedField></NeuralInput></NeuralInputs>\n"
                      "<NeuralLayer><Neuron id=\"1\" bias=\"0\"><Con from=\"0\" weight=\"1\"/></Neuron>"
                      "<Neuron id=\"2\" bias=\"1\"><Con from=\"0\" weight=\"1\"/></Neuron></NeuralLayer>\n" +
                      outputs + "</NeuralNetwork>\n");
    };
    const auto out = [](const char* neuron, const char* f) {
      return std::string("<NeuralOutput outputNeuron=\"") + neuron +
             "\"><DerivedField optype=\"continuous\" dataType=\"double\"><FieldRef field=\"" + f +
             "\"/></DerivedField></NeuralOutput>";
    };
    const std::string nn_rule = "NeuralNetwork.html: outputs of \"the corresponding target fields\" (P6.46, D95)";
    const std::string y_z = mf("x") + mf("y", "usageType=\"target\"") + mf("z", "usageType=\"target\"");
    expect("neural-one-target", nn_rule,
           nn(mf("x") + mf("y", "usageType=\"target\""), "<NeuralOutputs>" + out("1", "y") + "</NeuralOutputs>\n"), {});
    expect("neural-two-targets", nn_rule,
           nn(y_z, "<NeuralOutputs>" + out("2", "z") + out("1", "y") + "</NeuralOutputs>\n"), {});
    expect("neural-two-targets-predicted", nn_rule,
           nn(mf("x") + mf("y", "usageType=\"predicted\"") + mf("z", "usageType=\"predicted\""),
              "<NeuralOutputs>" + out("1", "y") + out("2", "z") + "</NeuralOutputs>\n"),
           {});
    expect("neural-target-no-output", nn_rule, nn(y_z, "<NeuralOutputs>" + out("2", "z") + "</NeuralOutputs>\n"),
           {"W-NEURAL-TARGET-NO-OUTPUT"});
    expect("neural-second-target-no-output", nn_rule,
           nn(y_z, "<NeuralOutputs>" + out("1", "y") + "</NeuralOutputs>\n"), {"W-NEURAL-TARGET-NO-OUTPUT"});
    expect("neural-no-outputs", nn_rule, nn(mf("x") + mf("y", "usageType=\"target\""), ""),
           {"W-NEURAL-TARGET-NO-OUTPUT"});
    // P6.67 (decision (32b), B148; D95 (a) amended): an output of a field
    // that is no target predicts no target (before P6.67 it was the target's);
    // with it the only output, the target has none.
    expect("neural-output-of-input", nn_rule,
           nn(mf("x") + mf("y", "usageType=\"target\""), "<NeuralOutputs>" + out("1", "x") + "</NeuralOutputs>\n"),
           {"W-NEURAL-OUTPUT-UNUSED", "W-NEURAL-TARGET-NO-OUTPUT"});
    {
      // P6.67 (32b): regression outputs of a field that is no target, by
      // the rule the engine reads (bind::neural_output_target).
      const std::string p67 =
          "NeuralNetwork.html: \"For scoring the normalization for the target field is used to denormalize the "
          "predicted value in the output neuron\" (P6.67, B148)";
      const std::string y_only = mf("x") + mf("y", "usageType=\"target\"");
      const auto nc = [](const char* neuron, const char* f) {
        return std::string("<NeuralOutput outputNeuron=\"") + neuron +
               "\"><DerivedField optype=\"continuous\" dataType=\"double\"><NormContinuous field=\"" + f +
               "\"><LinearNorm orig=\"0\" norm=\"0\"/><LinearNorm orig=\"10\" norm=\"1\"/></NormContinuous>"
               "</DerivedField></NeuralOutput>";
      };
      const auto lt = [](const char* name, const std::string& expression) {
        return std::string("<LocalTransformations><DerivedField name=\"") + name +
               "\" optype=\"continuous\" dataType=\"double\">" + expression +
               "</DerivedField></LocalTransformations>\n";
      };
      const auto line_of = [](const std::string& d, const std::string& needle) {
        return static_cast<std::uint32_t>(1 + std::count(d.begin(), d.begin() + d.find(needle), '\n'));
      };
      {
        const std::string d = nn(y_only, "<NeuralOutputs>" + nc("2", "x") + out("1", "y") + "</NeuralOutputs>\n");
        expect("p6.67-regression-input-first", p67, d, {"W-NEURAL-OUTPUT-UNUSED"});
        engine_message("p6.67-regression-input-message", d, line_of(d, "<NeuralOutputs>"),
                       "outputNeuron \"2\" reads field \"x\", which is no target of the model: the output predicts no "
                       "target and is left out of every target's prediction (NeuralNetwork.html: \"For scoring the "
                       "normalization for the target field is used to denormalize the predicted value in the output "
                       "neuron\"; P6.67, B148, D95)",
                       "W-NEURAL-OUTPUT-UNUSED");
      }
      expect("p6.67-regression-two-targets-input", p67,
             nn(y_z, "<NeuralOutputs>" + nc("2", "x") + out("2", "z") + out("1", "y") + "</NeuralOutputs>\n"),
             {"W-NEURAL-OUTPUT-UNUSED"});
      expect("p6.67-regression-two-targets-all-input", p67,
             nn(y_z, "<NeuralOutputs>" + nc("2", "x") + out("1", "x") + "</NeuralOutputs>\n"),
             {"W-NEURAL-OUTPUT-UNUSED", "W-NEURAL-OUTPUT-UNUSED", "W-NEURAL-TARGET-NO-OUTPUT",
              "W-NEURAL-TARGET-NO-OUTPUT"});
      expect("p6.67-regression-unknown-field", p67,
             nn(y_only, "<NeuralOutputs>" + out("2", "q") + out("1", "y") + "</NeuralOutputs>\n"),
             {"E-SCOPE-UNRESOLVED", "W-NEURAL-OUTPUT-UNUSED"});
      // A FieldRef of a DerivedField reads that DerivedField as its own: a
      // chain of aliases to the target decodes it, one to an input none.
      expect("p6.67-regression-chain-target", p67,
             nn(y_only, "<NeuralOutputs>" + out("1", "d") + "</NeuralOutputs>\n", lt("d", "<FieldRef field=\"y\"/>")),
             {});
      {
        const std::string d =
            nn(y_only, "<NeuralOutputs>" + out("2", "d") + out("1", "y") + "</NeuralOutputs>\n", lt("d", "<FieldRef field=\"x\"/>"));
        expect("p6.67-regression-chain-input", p67, d, {"W-NEURAL-OUTPUT-UNUSED"});
        engine_message("p6.67-regression-chain-message", d, line_of(d, "<NeuralOutputs>"),
                       "outputNeuron \"2\" reads field \"d\", a DerivedField of field \"x\", which is no "
                       "target of the model: the output predicts no target and is left out of every target's "
                       "prediction (NeuralNetwork.html: \"For scoring the normalization for the target field is used "
                       "to denormalize the predicted value in the output neuron\"; P6.67, B148, D95)",
                       "W-NEURAL-OUTPUT-UNUSED");
      }
      {
        // P6.68 (decision (33a), D118 amended): the field of an output's
        // NormContinuous is followed through aliases too (before P6.68 a
        // NormContinuous of d was left out, with no output of y left), and
        // (33b, B149) a FieldRef of a NormContinuous of y decodes y; (33d)
        // the message names each field once.
        const std::string p68 =
            "NeuralNetwork.html: \"the scoring procedure must apply the inverse of the normalization\" (P6.68, "
            "D118, B149)";
        const std::string alias_y = lt("d", "<FieldRef field=\"y\"/>");
        expect("p6.68-norm-of-alias-target", p68, nn(y_only, "<NeuralOutputs>" + nc("1", "d") + "</NeuralOutputs>\n", alias_y),
               {});
        expect("p6.68-fieldref-of-norm-target", p68,
               nn(y_only, "<NeuralOutputs>" + out("1", "d") + "</NeuralOutputs>\n",
                  lt("d", "<NormContinuous field=\"y\"><LinearNorm orig=\"0\" norm=\"0\"/><LinearNorm orig=\"20\" "
                          "norm=\"1\"/></NormContinuous>")),
               {});
        expect("p6.68-norm-of-norm-target", p68,
               nn(y_only, "<NeuralOutputs>" + nc("1", "d") + "</NeuralOutputs>\n",
                  lt("d", "<NormContinuous field=\"y\"><LinearNorm orig=\"0\" norm=\"0\"/><LinearNorm orig=\"20\" "
                          "norm=\"1\"/></NormContinuous>")),
               {});
        const std::string tail =
            ", which is no target of the model: the output predicts no target and is left out of every target's "
            "prediction (NeuralNetwork.html: \"For scoring the normalization for the target field is used to "
            "denormalize the predicted value in the output neuron\"; P6.67, B148, D95)";
        {
          const std::string d =
              nn(y_only, "<NeuralOutputs>" + nc("2", "d") + out("1", "y") + "</NeuralOutputs>\n", lt("d", "<FieldRef field=\"x\"/>"));
          expect("p6.68-norm-of-alias-input", p68, d, {"W-NEURAL-OUTPUT-UNUSED"});
          engine_message("p6.68-norm-of-alias-input-message", d, line_of(d, "<NeuralOutputs>"),
                         "outputNeuron \"2\" reads field \"d\", a DerivedField of field \"x\"" + tail,
                         "W-NEURAL-OUTPUT-UNUSED");
        }
        {
          const std::string two =
              "<LocalTransformations><DerivedField name=\"e\" optype=\"continuous\" dataType=\"double\"><FieldRef "
              "field=\"x\"/></DerivedField><DerivedField name=\"d\" optype=\"continuous\" dataType=\"double\">"
              "<FieldRef field=\"e\"/></DerivedField></LocalTransformations>\n";
          const std::string d = nn(y_only, "<NeuralOutputs>" + out("2", "d") + out("1", "y") + "</NeuralOutputs>\n", two);
          expect("p6.68-chain-two-input", p68, d, {"W-NEURAL-OUTPUT-UNUSED"});
          engine_message("p6.68-chain-two-input-message", d, line_of(d, "<NeuralOutputs>"),
                         "outputNeuron \"2\" reads field \"d\", which through DerivedField \"e\" reads field \"x\"" + tail,
                         "W-NEURAL-OUTPUT-UNUSED");
        }
        {
          const std::string d =
              nn(y_only, "<NeuralOutputs>" + out("2", "d") + out("1", "y") + "</NeuralOutputs>\n",
                 lt("d", "<Apply function=\"+\"><FieldRef field=\"y\"/><Constant>1</Constant></Apply>"));
          expect("p6.68-chain-apply", p68, d, {"W-NEURAL-OUTPUT-UNUSED"});
          engine_message("p6.68-chain-apply-message", d, line_of(d, "<NeuralOutputs>"),
                         "outputNeuron \"2\" reads field \"d\", a DerivedField whose expression the output does not "
                         "read through" + tail,
                         "W-NEURAL-OUTPUT-UNUSED");
        }
      }
      // Without a target MiningField every output stays the target's (D95
      // (a)): no W-NEURAL-OUTPUT-UNUSED (y, outside the MiningSchema, is read
      // as a pass-through, Q3).
      expect("p6.67-regression-no-target-miningfield", p67,
             nn(mf("x"), "<NeuralOutputs>" + nc("2", "x") + out("1", "y") + "</NeuralOutputs>\n"), {"W-SCOPE-IMPLICIT"});
    }
    // The Target of the second target applies to its prediction: no
    // W-TARGET-IGNORED (P6.42 gave it, the model's target being y).
    const std::string both = "<NeuralOutputs>" + out("1", "y") + out("2", "z") + "</NeuralOutputs>\n";
    expect("neural-second-target-applied", nn_rule,
           nn(y_z, both, "<Targets><Target field=\"z\" rescaleFactor=\"2\"/></Targets>\n"), {});
    expect("neural-second-target-duplicate-values", nn_rule,
           nn(y_z, both,
              "<Targets><Target field=\"z\"><TargetValue value=\"1\" defaultValue=\"1\"/>"
              "<TargetValue value=\"1.0\" defaultValue=\"2\"/></Target></Targets>\n"),
           {"W-NEURAL-TARGET-UNEXPOSED", "W-TARGET-IGNORED"});
    // z's Target with an attribute that is not of its XSD type: it was never
    // built before P6.46 (the engine's Target constructor refuses it), so the
    // document loads; z is not predicted and its Target not applied.
    expect("neural-second-target-malformed-target", nn_rule,
           nn(y_z, both, "<Targets><Target field=\"z\" min=\"abc\"/></Targets>\n"),
           {"E-ATTRIBUTE-MALFORMED", "W-NEURAL-TARGET-UNEXPOSED", "W-TARGET-IGNORED"});
    // A classification network over string targets.
    const auto nc = [](const std::string& outputs, const std::string& y_values = "<Value value=\"a\"/><Value value=\"b\"/>") {
      return pmml(field("x", "double") + field("y", "string", "categorical", y_values) +
                      field("z", "string", "categorical", "<Value value=\"a\"/><Value value=\"b\"/>"),
                  "<NeuralNetwork functionName=\"classification\" activationFunction=\"identity\">\n<MiningSchema>" +
                      mf("x") + mf("y", "usageType=\"target\"") + mf("z", "usageType=\"target\"") +
                      "</MiningSchema>\n<NeuralInputs><NeuralInput id=\"0\"><DerivedField optype=\"continuous\" "
                      "dataType=\"double\"><FieldRef field=\"x\"/></DerivedField></NeuralInput></NeuralInputs>\n"
                      "<NeuralLayer><Neuron id=\"1\" bias=\"0\"><Con from=\"0\" weight=\"1\"/></Neuron>"
                      "<Neuron id=\"2\" bias=\"1\"><Con from=\"0\" weight=\"1\"/></Neuron>"
                      "<Neuron id=\"3\" bias=\"0\"><Con from=\"0\" weight=\"-1\"/></Neuron>"
                      "<Neuron id=\"4\" bias=\"1\"><Con from=\"0\" weight=\"0\"/></Neuron></NeuralLayer>\n"
                      "<NeuralOutputs>" + outputs + "</NeuralOutputs>\n</NeuralNetwork>\n");
    };
    const auto nd = [](const char* neuron, const char* f, const char* v) {
      return std::string("<NeuralOutput outputNeuron=\"") + neuron +
             "\"><DerivedField optype=\"categorical\" dataType=\"string\"><NormDiscrete field=\"" + f +
             "\" value=\"" + v + "\"/></DerivedField></NeuralOutput>";
    };
    const std::string y_out = nd("1", "y", "a") + nd("2", "y", "b");
    expect("neural-classification-two-targets", nn_rule, nc(y_out + nd("3", "z", "a") + nd("4", "z", "b")), {});
    // z's "a " and "a" are one class of z (P6.28): before P6.46 they were
    // read as classes of y, which keeps "a " apart by its Value, so the
    // document loaded; z is not predicted.
    expect("neural-second-target-merged-classes", nn_rule,
           nc(nd("1", "y", "a") + nd("2", "y", "b") + nd("3", "z", "a ") + nd("4", "z", "a"),
              "<Value value=\"a \"/><Value value=\"a\"/><Value value=\"b\"/>"),
           {"W-CATEGORY-TRAILING-BLANKS", "W-CATEGORY-TRAILING-BLANKS", "W-NEURAL-TARGET-UNEXPOSED"});
    {
      // z's Target with TargetValues "a" and "a ", one class of z (P6.28): it
      // was never applied before P6.46, so the document loads; z is not
      // predicted and its Target not applied.
      std::string doc = nc(y_out + nd("3", "z", "a") + nd("4", "z", "b"));
      doc.replace(doc.find("<NeuralInputs>"), 0,
                  "<Targets><Target field=\"z\"><TargetValue value=\"a\" priorProbability=\"0.5\"/>"
                  "<TargetValue value=\"a \" priorProbability=\"0.5\"/></Target></Targets>\n");
      expect("neural-second-target-merged-target-values", nn_rule, doc,
             {"W-CATEGORY-TRAILING-BLANKS", "W-NEURAL-TARGET-UNEXPOSED", "W-TARGET-IGNORED"});
    }
    expect("neural-second-target-not-a-class", nn_rule, nc(y_out + out("3", "z")),
           {"W-CAST-NARROWING", "W-NEURAL-TARGET-UNEXPOSED"});
    // Decided 2026-11-27 after P6.48 (20): a target without NeuralOutputs gets
    // no prediction from the network, so its Target's priors (classification)
    // or defaultValue (regression) apply when stated (Targets.html:
    // priorProbability "is used if the prediction logic itself did not
    // produce a result"), else it has no prediction; the warning says which.
    {
      const auto message_of = [](const std::string& doc) {
        const Binder b(doc);
        std::string message;
        for (const Diagnostic& d : b.diagnostics().all())
          if (d.code == "W-NEURAL-TARGET-NO-OUTPUT") message += d.message;
        return message;
      };
      const auto with_targets = [](std::string doc, const std::string& targets) {
        doc.replace(doc.find("<NeuralInputs>"), 0, targets);
        return doc;
      };
      const auto has = [](const std::string& message, const std::string& part) {
        return message.find(part) != std::string::npos;
      };
      const std::string none_reg = message_of(nn(y_z, "<NeuralOutputs>" + out("1", "y") + "</NeuralOutputs>\n"));
      check(has(none_reg, "no NeuralOutput decodes target \"z\": the network gives it no prediction; no Target of "
                          "it states defaultValue, so it has no prediction"),
            "neural-no-output-message-none", nn_rule + "\n    got: " + none_reg);
      const std::string z_default = with_targets(nn(y_z, "<NeuralOutputs>" + out("1", "y") + "</NeuralOutputs>\n"),
                                                 "<Targets><Target field=\"z\"><TargetValue defaultValue=\"7\"/>"
                                                 "</Target></Targets>\n");
      expect("neural-second-target-no-output-default", nn_rule, z_default, {"W-NEURAL-TARGET-NO-OUTPUT"});
      const std::string default_reg = message_of(z_default);
      check(has(default_reg, "no NeuralOutput decodes target \"z\": the network gives it no prediction; its "
                             "Target's defaultValue applies"),
            "neural-no-output-message-default", nn_rule + "\n    got: " + default_reg);
      const std::string priors = "<TargetValue value=\"a\" priorProbability=\"0.4\"/>"
                                 "<TargetValue value=\"b\" priorProbability=\"0.6\"/></Target></Targets>\n";
      const std::string z_priors = with_targets(nc(y_out), "<Targets><Target field=\"z\">" + priors);
      expect("neural-second-target-no-output-priors", nn_rule, z_priors, {"W-NEURAL-TARGET-NO-OUTPUT"});
      const std::string priors_cls = message_of(z_priors);
      check(has(priors_cls, "no NeuralOutput decodes target \"z\": the network gives it no prediction; its "
                            "Target's priors apply"),
            "neural-no-output-message-priors", nn_rule + "\n    got: " + priors_cls);
      // The model's target y: the Target without field is its own (P6.42).
      const std::string y_priors =
          with_targets(nc(nd("3", "z", "a") + nd("4", "z", "b")), "<Targets><Target>" + priors);
      expect("neural-target-no-output-priors", nn_rule, y_priors, {"W-NEURAL-TARGET-NO-OUTPUT"});
      const std::string priors_model = message_of(y_priors);
      check(has(priors_model, "no NeuralOutput decodes the model's target \"y\": the network gives it no "
                              "prediction; its Target's priors apply"),
            "neural-no-output-message-model-priors", nn_rule + "\n    got: " + priors_model);
      // A Target of y2 without priors (only a displayValue) leaves it none.
      const std::string none_cls = message_of(with_targets(
          nc(y_out), "<Targets><Target field=\"z\"><TargetValue value=\"a\" displayValue=\"A\"/></Target></Targets>\n"));
      check(has(none_cls, "no NeuralOutput decodes target \"z\": the network gives it no prediction; no Target of "
                          "it states priorProbability, so it has no prediction"),
            "neural-no-output-message-none-cls", nn_rule + "\n    got: " + none_cls);
    }
  }

  // The model's target is its first target MiningField whatever it names
  // (bind::target_mining_field, the engine's MiningSchema::target_name): a
  // segment's target d, a DerivedField of its MiningModel. Verifier probes
  // ver/p q1-q3 of the unverified P6.42 attempt, whose engine took DataField
  // targets only.
  const auto seg = [&](const std::string& mining, const std::string& targets) {
    return pmml(field("x", "double") + field("y", "double"),
                "<MiningModel functionName=\"regression\">\n<MiningSchema>" + mf("x") +
                    mf("y", "usageType=\"target\"") + "</MiningSchema>\n" +
                    lt(derived("d", "double", ref("x"))) +
                    "<Segmentation multipleModelMethod=\"selectFirst\"><Segment id=\"1\"><True/>\n" +
                    regression(mf("x") + mining, "<Targets>" + targets + "</Targets>\n") +
                    "</Segment></Segmentation>\n</MiningModel>\n");
  };
  const std::string d_target = mf("d", "usageType=\"target\"");
  expect("target-derived", tg_rule, seg(d_target, "<Target field=\"d\" rescaleFactor=\"10\"/>"), {});
  expect("target-derived-predicted", tg_rule,
         seg(mf("d", "usageType=\"predicted\""), "<Target field=\"d\" rescaleFactor=\"10\"/>"), {});
  expect("target-derived-without-field", tg_rule,
         seg(d_target, "<Target field=\"d\" rescaleFactor=\"10\"/><Target rescaleConstant=\"1\"/>"),
         {"W-TARGET-IGNORED"});
  expect("target-derived-first", tg_rule,
         seg(d_target + mf("y", "usageType=\"target\""), "<Target field=\"y\" rescaleFactor=\"10\"/>"),
         {"W-TARGET-IGNORED"});
  expect("target-derived-second", tg_rule,
         seg(mf("y", "usageType=\"target\"") + d_target, "<Target field=\"y\" rescaleFactor=\"10\"/>"), {});

  // P6.28 (D69): a class text of a categorical string target made only of
  // blanks reads as the empty string, no class: an error, not the
  // W-CATEGORY-TRAILING-BLANKS a text with a class left keeps.
  {
    const std::string y = field("x", "double") + field("y", "string", "categorical");
    const std::string ms = "<MiningSchema>" + mf("x") + mf("y", "usageType=\"target\"") + "</MiningSchema>";
    const auto tree_score = [&](const std::string& score) {
      return pmml(y, "<TreeModel functionName=\"classification\">" + ms + "<Node score=\"" + score +
                         "\"><True/></Node></TreeModel>");
    };
    expect("target-class-blanks", "DataDictionary.html: \"categorical values in PMML must not have trailing blanks\"",
           tree_score("a "), {"W-CATEGORY-TRAILING-BLANKS"});
    expect("target-class-blanks-only", "DataDictionary.html: \"categorical values in PMML must not have trailing blanks\"",
           tree_score(" "), {"E-VALUE-MALFORMED"});
    expect("target-class-blanks-only-output",
           "Output.html: \"the attribute value indicates the category\"; DataDictionary.html, trailing blanks",
           pmml(y, "<TreeModel functionName=\"classification\">" + ms +
                       "<Output><OutputField name=\"o\" optype=\"continuous\" dataType=\"double\" "
                       "feature=\"probability\" value=\"\t\"/></Output><Node score=\"a\"><True/></Node></TreeModel>"),
           {"E-VALUE-MALFORMED"});
  }

  // ---- enumerations, XSD types
  expect("enum-optype", "pmml-4-4.xsd OPTYPE", pmml(field("x", "double", "nominal"), regression(mf("x"))), {"E-ENUM"});
  expect("enum-datatype", "pmml-4-4.xsd DATATYPE", pmml(field("x", "int"), regression(mf("x"))), {"E-ENUM"});
  expect("enum-operator", "TreeModel.html SimplePredicate@operator",
         pmml(kNum, tree(kTree, "<SimplePredicate field=\"x\" operator=\"lt\" value=\"1\"/>")), {"E-ENUM"});
  expect("exponent-int-number", "pmml-4-4.xsd NumericPredictor@exponent INT-NUMBER (B7)",
         pmml(kNum, "<RegressionModel functionName=\"regression\"><MiningSchema>" + kMining +
                        "</MiningSchema><RegressionTable intercept=\"0\"><NumericPredictor name=\"x\" exponent=\"2.5\" "
                        "coefficient=\"1\"/></RegressionTable></RegressionModel>"),
         {"E-ATTRIBUTE-MALFORMED"});
  expect("interval-categorical", "DataDictionary.html: \"Intervals are not allowed for non-continuous fields\"",
         pmml(field("x", "double", "categorical", "<Interval closure=\"closedClosed\" leftMargin=\"0\"/>"),
              regression(mf("x"))),
         {"E-FORBIDDEN"});
  expect("interval-margins", "DataDictionary.html: \"at least one value must be defined\"",
         pmml(field("x", "double", "continuous", "<Interval closure=\"closedClosed\"/>"), regression(mf("x"))),
         {"E-REQUIRED"});

  // ---- Output and Targets
  const auto output = [](const std::string& fields) { return "<Output>" + fields + "</Output>"; };
  expect("output-predicted-narrowing", "§3.4 / Q2: an integer OutputField over a double prediction (B24)",
         pmml(kNum,
              regression(kMining, output("<OutputField name=\"o\" dataType=\"integer\" feature=\"predictedValue\"/>"))),
         {"W-CAST-NARROWING"});
  expect(
      "output-probability-boolean", "§3.4: probability is double; boolean narrows (B24)",
      pmml(kNum, regression(kMining, output("<OutputField name=\"o\" dataType=\"boolean\" feature=\"probability\"/>"))),
      {"W-CAST-NARROWING"});
  expect("output-no-datatype", "pmml-4-4.xsd: OutputField@dataType use=\"required\"",
         pmml(kNum, regression(kMining, output("<OutputField name=\"o\" feature=\"predictedValue\"/>"))),
         {"W-OUTPUT-NO-DATATYPE"});
  expect("output-transformed-needs-expression", "Output.html: \"OutputField must contain an EXPRESSION\"",
         pmml(kNum, regression(kMining,
                               output("<OutputField name=\"o\" dataType=\"double\" feature=\"transformedValue\"/>"))),
         {"E-REQUIRED"});
  expect("targetvalue-integer", "§3.4: TargetValue@value read by the rule (D22)",
         pmml(field("x", "double") + field("t", "integer", "categorical"),
              "<TreeModel functionName=\"classification\"><MiningSchema>" + mf("x") + mf("t", "usageType=\"target\"") +
                  "</MiningSchema><Targets><Target field=\"t\"><TargetValue value=\"4.0\"/></Target></Targets>"
                  "<Node score=\"4\"><True/></Node></TreeModel>"),
         {"W-TEXT-WIDENED"});
  expect("node-score-target", "§3.4: category values by the rule (Node@score is a value of the target)",
         pmml(field("x", "double") + field("t", "integer", "categorical"),
              "<TreeModel functionName=\"classification\"><MiningSchema>" + mf("x") + mf("t", "usageType=\"target\"") +
                  "</MiningSchema><Node score=\"yes\"><True/></Node></TreeModel>"),
         {"E-VALUE-MALFORMED"});

  // ---- unsupported, never silent
  expect("temporal", "§2.1 / Q8: date types are double until P10",
         pmml(kNum + field("dt", "date"), regression(kMining)), {"U-TEMPORAL"});
  expect("aggregate", "§3.4: \"Aggregate, Lag -> load error unsupported\"",
         in_model(derived("u", "double", "<Aggregate field=\"x\" function=\"sum\"/>")), {"U-ELEMENT"});
  expect("define-function", "§3.4: DefineFunction out of scope",
         pmml(kNum,
              "<TransformationDictionary><DefineFunction name=\"f\" optype=\"continuous\" dataType=\"double\">"
              "<ParameterField name=\"p\"/>" +
                  ref("p") + "</DefineFunction></TransformationDictionary>" +
                  regression(kMining, lt(derived("u", "double", call("f", ref("x")))))),
         {"U-ELEMENT", "U-USER-FUNCTION"});
  expect("unknown-body-element", "the project rule: no silent skips",
         pmml(kNum, tree(kTree, "<True/>", "<ModelStats/>")), {"U-ELEMENT"});
  expect("not-xml", "the document must be XML", "<PMML><DataDictionary>", {"E-XML"});
  expect("clean", "a document with nothing to report", in_model(derived("u", "double", ref("x"))), {});

  // ---- namespaces (P6.49, utils/xml_namespace.h). Namespaces in XML 1.0
  // §1: an element's name is its namespace name and local name; §6.2: "A
  // default namespace declaration applies to all unprefixed element names
  // within its scope"; GeneralStructure.html: "PMML cannot be mixed with
  // content of a different namespace"; pmml-4-4.xsd: Extension and row hold
  // `<xs:any processContents="skip"/>`.
  {
    const std::string ns_rule = "an element is its namespace and local name; the prefix is not significant";
    // Every element of `doc` prefixed `p`, the root's default namespace
    // declaration made the binding of `p`.
    const auto prefixed = [](const std::string& doc, const std::string& p) {
      std::string out;
      for (std::size_t i = 0; i < doc.size(); i++) {
        out += doc[i];
        if (doc[i] != '<' || i + 1 >= doc.size() || doc[i + 1] == '?' || doc[i + 1] == '!') continue;
        if (doc[i + 1] == '/') {
          out += '/';
          i++;
        }
        out += p + ":";
      }
      const std::string from = "xmlns=\"http://www.dmg.org/PMML-4_4\"";
      return out.replace(out.find(from), from.size(), "xmlns:" + p + "=\"http://www.dmg.org/PMML-4_4\"");
    };
    const std::string body = in_model(derived("u", "double", call("+", ref("x") + constant("1"))));
    expect("ns-prefixed", ns_rule, prefixed(body, "p"), {});
    // Diagnostics of a prefixed document are those of the unprefixed one, on
    // the same lines.
    {
      const std::string bad = in_model(derived("u", "double", ref("nowhere")));
      const Binder plain(bad), with_prefix(prefixed(bad, "pmml"));
      check(dump(plain) == dump(with_prefix) && codes_of(plain) == std::vector<std::string>{"E-SCOPE-UNRESOLVED"},
            "ns-prefixed-same-diagnostics",
            ns_rule + "\n    plain:\n" + dump(plain) + "    prefixed:\n" + dump(with_prefix));
    }
    const auto replace_once = [](std::string doc, const std::string& from, const std::string& to) {
      return doc.replace(doc.find(from), from.size(), to);
    };
    const std::string root = "<PMML xmlns=\"http://www.dmg.org/PMML-4_4\" version=\"4.4\">";
    expect("ns-none", "pmml-4-4.xsd declares every element in its targetNamespace",
           replace_once(body, root, "<PMML version=\"4.4\">"), {"W-NAMESPACE-NOT-PMML"});
    expect("ns-root-foreign", "pmml-4-4.xsd declares every element in its targetNamespace",
           replace_once(body, root, "<PMML xmlns=\"urn:example:x\" version=\"4.4\">"), {"W-NAMESPACE-NOT-PMML"});
    expect("ns-https", "the PMML 4.4.1 schema's targetNamespace is https://www.dmg.org/PMML-4_4",
           replace_once(prefixed(body, "p"), "\"http://www.dmg.org/PMML-4_4\"", "\"https://www.dmg.org/PMML-4_4\""),
           {});
    expect("ns-foreign-outside-extension", "PMML cannot be mixed with content of a different namespace",
           replace_once(body, "<Header/>", "<Header/>\n<x:Thing xmlns:x=\"urn:example:x\"><x:DataField/></x:Thing>"),
           {"W-ELEMENT-FOREIGN"});
    expect("ns-undeclared-prefix", "Namespace constraint: Prefix Declared",
           replace_once(body, "<Header/>", "<Header/>\n<z:Thing/>"), {"W-ELEMENT-FOREIGN"});
    expect("ns-foreign-in-extension", "Extension: xs:any processContents=\"skip\"",
           replace_once(body, "<Header/>",
                        "<Header><Extension><x:Thing xmlns:x=\"urn:example:x\"/><Foo xmlns=\"urn:example:y\"/>"
                        "</Extension></Header>"),
           {});
    expect("ns-default-foreign", "an unprefixed element is read as a PMML element, with a warning",
           replace_once(body, "<Header/>", "<Header xmlns=\"urn:example:y\"/>"), {"W-NAMESPACE-NOT-PMML"});
    expect("ns-default-pmml-again", "a default namespace re-declared as PMML's",
           replace_once(prefixed(body, "p"), "<p:Header/>", "<Header xmlns=\"http://www.dmg.org/PMML-4_4\"/>"), {});
    // A root PMML element in another namespace is the PMML element (as
    // xmlns="urn:x" is, which loaded before P6.49): its DataDictionary is
    // looked for.
    expect("ns-foreign-root", "the root element must be PMML",
           "<p:PMML xmlns:p=\"urn:x\" version=\"4.4\"><p:Header/></p:PMML>", {"E-REQUIRED", "W-NAMESPACE-NOT-PMML"});
    expect("ns-root-undeclared", "Namespace constraint: Prefix Declared", "<p:PMML version=\"4.4\"/>", {"E-XML"});
  }

  // ---- P6.51 (B125): entries the spec constrains that the engine reads
  // without merging: a warning each; the documents load and score as before.
  // P6.56, decision (23a): an AssociationRule id twice (E-KEY-DUPLICATE) and
  // an unknown Item or Itemset reference (E-ASSOCIATION-REF-UNKNOWN) are
  // load errors (test/strict_parse.cc approved_load_errors).
  {
    const std::string np_rule =
        "Regression.html: \"a RegressionTable must not have multiple NumericPredictors with the same name\"";
    const auto table = [](const std::string& predictors) {
      return pmml(field("x", "double") + field("z", "double") + field("y", "double"),
                  "<RegressionModel functionName=\"regression\">\n<MiningSchema>" + mf("x") + mf("z") +
                      mf("y", "usageType=\"target\"") + "</MiningSchema>\n<RegressionTable intercept=\"0\">" +
                      predictors + "</RegressionTable>\n</RegressionModel>\n");
    };
    const auto np = [](const std::string& name, const std::string& extra = "") {
      return "<NumericPredictor name=\"" + name + "\" coefficient=\"1\"" + extra + "/>";
    };
    expect("numeric-predictor-twice", np_rule, table(np("x") + np("x")), {"W-NUMERIC-PREDICTOR-TWICE"});
    expect("numeric-predictor-twice-exponent", np_rule, table(np("x") + np("z") + np("x", " exponent=\"2\"")),
           {"W-NUMERIC-PREDICTOR-TWICE"});
    expect("numeric-predictor-three-times", np_rule, table(np("x") + np("x") + np("x")),
           {"W-NUMERIC-PREDICTOR-TWICE", "W-NUMERIC-PREDICTOR-TWICE"});
    expect("numeric-predictor-once", np_rule, table(np("x") + np("z")), {});
    // One field in two RegressionTables, and a CategoricalPredictor beside a
    // NumericPredictor of one name: not two NumericPredictors of one table.
    expect("numeric-predictor-two-tables", np_rule,
           pmml(field("x", "double") + field("y", "string", "categorical"),
                "<RegressionModel functionName=\"classification\">\n<MiningSchema>" + mf("x") +
                    mf("y", "usageType=\"target\"") +
                    "</MiningSchema>\n<RegressionTable intercept=\"0\" "
                    "targetCategory=\"a\">" +
                    np("x") +
                    "</RegressionTable><RegressionTable intercept=\"0\" "
                    "targetCategory=\"b\">" +
                    np("x") + "</RegressionTable>\n</RegressionModel>\n"),
           {});
    {
      const Binder b(table(np("x") + np("z") + np("x")));
      const auto& all = b.diagnostics().all();
      check(all.size() == 1 && all[0].message.find("NumericPredictors 1 and 3 of the table name field \"x\"; both "
                                                   "terms are summed") != std::string::npos,
            "numeric-predictor-twice-message", np_rule + "\n" + dump(b));
    }

    // P6.53 (B132): PredictorTerm@name names the term, no field; a name
    // equal to a field of the model's scope is a warning.
    {
      const std::string pt_rule =
          "Regression.html: PredictorTerm name \"should be unique from any other field names with the scope of "
          "this RegressionModel\"";
      const auto term = [](const std::string& name_attr, const std::string& before = "",
                           const std::string& dictionary = "", const std::string& output = "") {
        return pmml(field("s", "string", "categorical") + field("x", "double") + field("y", "double"),
                    dictionary + "<RegressionModel functionName=\"regression\">\n<MiningSchema>" + mf("s") +
                        mf("x") + mf("y", "usageType=\"target\"") + "</MiningSchema>\n" + output + before +
                        "<RegressionTable intercept=\"1\"><PredictorTerm " + name_attr +
                        " coefficient=\"1\">" + ref("x") + ref("x") +
                        "</PredictorTerm></RegressionTable>\n</RegressionModel>\n");
      };
      const std::string d = derived("d", "double", ref("x"));
      expect("predictor-term-names-td", pt_rule, term("name=\"d\"", "", td(d)), {"W-PREDICTOR-TERM-NAMES-FIELD"});
      expect("predictor-term-names-local", pt_rule, term("name=\"d\"", lt(d)), {"W-PREDICTOR-TERM-NAMES-FIELD"});
      expect("predictor-term-names-miningfield", pt_rule, term("name=\"x\""), {"W-PREDICTOR-TERM-NAMES-FIELD"});
      expect("predictor-term-names-output", pt_rule,
             term("name=\"o\"", "", "",
                  "<Output><OutputField name=\"o\" feature=\"predictedValue\" dataType=\"double\" "
                  "optype=\"continuous\"/></Output>\n"),
             {"W-PREDICTOR-TERM-NAMES-FIELD"});
      // A DataField the MiningSchema does not list: lookup() resolves it
      // (Q3, the implicit pass-through from the Document scope), so it is a
      // field name of the document the term's name would shadow: warned.
      expect("predictor-term-names-unlisted-datafield", pt_rule,
             pmml(field("s", "string", "categorical") + field("x", "double") + field("y", "double") +
                      field("z", "double"),
                  "<RegressionModel functionName=\"regression\">\n<MiningSchema>" + mf("s") + mf("x") +
                      mf("y", "usageType=\"target\"") +
                      "</MiningSchema>\n<RegressionTable intercept=\"1\"><PredictorTerm name=\"z\" "
                      "coefficient=\"1\">" +
                      ref("x") + ref("x") + "</PredictorTerm></RegressionTable>\n</RegressionModel>\n"),
             {"W-PREDICTOR-TERM-NAMES-FIELD"});
      expect("predictor-term-own-name", pt_rule, term("name=\"x_squared\"", "", td(d)), {});
      expect("predictor-term-no-name", pt_rule, term(""), {});
    }

    const auto association = [](const std::string& body) {
      return pmml(field("a", "integer") + field("b", "integer") + field("c", "integer"),
                  "<AssociationModel functionName=\"associationRules\" numberOfTransactions=\"10\" "
                  "minimumSupport=\"0.1\" minimumConfidence=\"0.1\" numberOfItems=\"3\" numberOfItemsets=\"3\" "
                  "numberOfRules=\"2\">\n<MiningSchema>" +
                      mf("a") + mf("b") + mf("c") + "</MiningSchema>\n" + body + "</AssociationModel>\n");
    };
    const std::string items = "<Item id=\"1\" value=\"a\"/><Item id=\"2\" value=\"b\"/><Item id=\"3\" value=\"c\"/>";
    const std::string sets =
        "<Itemset id=\"A\"><ItemRef itemRef=\"1\"/></Itemset><Itemset id=\"B\"><ItemRef "
        "itemRef=\"2\"/></Itemset><Itemset id=\"C\"><ItemRef itemRef=\"3\"/></Itemset>";
    const auto rule = [](const std::string& attrs) {
      return "<AssociationRule " + attrs + " support=\"0.5\" confidence=\"0.5\"/>";
    };
    const std::string r1 = rule("id=\"R1\" antecedent=\"A\" consequent=\"C\"");
    const std::string r2 = rule("id=\"R2\" antecedent=\"B\" consequent=\"C\"");
    const std::string id_rule =
        "AssociationRules.html: id \"An identification to uniquely identify an association rule\"";
    const std::string ref_rule =
        "AssociationRules.html: itemRef \"Contains the identification of an item\"; "
        "antecedent \"The id value of the itemset\"";
    const std::string value_rule =
        "AssociationRules.html: \"an AssocationModel must not have different instances "
        "of Item where the values of the value, field, and category attribute are all "
        "the same\"";
    expect("association-clean", id_rule, association(items + sets + r1 + r2), {});
    expect("association-rule-id-twice", id_rule,
           association(items + sets + r1 + rule("id=\"R1\" antecedent=\"B\" consequent=\"C\"")), {"E-KEY-DUPLICATE"});
    // A rule without id is reported by its position: "1" for the first.
    expect("association-rule-id-position", id_rule,
           association(items + sets + rule("antecedent=\"A\" consequent=\"C\"") +
                       rule("id=\"1\" antecedent=\"B\" consequent=\"C\"")),
           {"E-KEY-DUPLICATE"});
    expect("association-rule-id-absent", id_rule,
           association(items + sets + rule("antecedent=\"A\" consequent=\"C\"") +
                       rule("antecedent=\"B\" consequent=\"C\"")),
           {});
    // One rule twice (the same antecedent and consequent): the spec does not
    // constrain it.
    expect("association-rule-pair-twice", id_rule,
           association(items + sets + r1 + rule("id=\"R2\" antecedent=\"A\" consequent=\"C\"")), {});
    expect("association-itemref-unknown", ref_rule,
           association(items +
                       "<Itemset id=\"A\"><ItemRef itemRef=\"1\"/><ItemRef itemRef=\"9\"/></Itemset>"
                       "<Itemset id=\"C\"><ItemRef itemRef=\"3\"/></Itemset>" +
                       r1),
           {"E-ASSOCIATION-REF-UNKNOWN"});
    // An Item listed after the Itemsets is not a forward reference (the
    // schema lists every Item first); an ItemRef naming an Itemset id is no
    // Item.
    expect("association-itemref-itemset-id", ref_rule,
           association(items +
                       "<Itemset id=\"A\"><ItemRef itemRef=\"C\"/></Itemset><Itemset id=\"C\"><ItemRef "
                       "itemRef=\"3\"/></Itemset>" +
                       r1),
           {"E-ASSOCIATION-REF-UNKNOWN"});
    expect("association-antecedent-unknown", ref_rule,
           association(items + sets + rule("id=\"R1\" antecedent=\"Z\" consequent=\"C\"") + r2),
           {"E-ASSOCIATION-REF-UNKNOWN"});
    expect("association-both-unknown", ref_rule,
           association(items + sets + rule("id=\"R1\" antecedent=\"Z\" consequent=\"1\"") + r2),
           {"E-ASSOCIATION-REF-UNKNOWN", "E-ASSOCIATION-REF-UNKNOWN"});
    // One ItemRef twice in an Itemset: a set member written twice (P6.40).
    expect("association-itemref-twice", ref_rule,
           association(items +
                       "<Itemset id=\"A\"><ItemRef itemRef=\"1\"/><ItemRef itemRef=\"1\"/></Itemset>"
                       "<Itemset id=\"C\"><ItemRef itemRef=\"3\"/></Itemset>" +
                       r1),
           {});
    expect(
        "association-item-value-twice", value_rule,
        association("<Item id=\"1\" value=\"a\"/><Item id=\"2\" value=\"a\"/><Item id=\"3\" value=\"c\"/>" + sets + r1),
        {"W-ITEM-VALUE-TWICE"});
    // The field or the category tells them apart: no warning.
    expect("association-item-value-field", value_rule,
           association("<Item id=\"1\" value=\"a\" field=\"a\" category=\"1\"/><Item id=\"2\" value=\"a\" "
                       "field=\"b\" category=\"1\"/><Item id=\"3\" value=\"a\" field=\"a\" category=\"2\"/><Item "
                       "id=\"4\" value=\"a\"/>" +
                       sets + r1),
           {});
    expect("association-item-value-field-twice", value_rule,
           association("<Item id=\"1\" value=\"a\" field=\"a\" category=\"1\"/><Item id=\"2\" value=\"a\" "
                       "field=\"a\" category=\"1\"/><Item id=\"3\" value=\"c\"/>" +
                       sets + r1),
           {"W-ITEM-VALUE-TWICE"});
    {
      const Binder b(association(items + sets + r1 + rule("antecedent=\"A\" consequent=\"Z\"") +
                                 rule("id=\"2\" antecedent=\"B\" consequent=\"C\"")));
      const std::string d = dump(b);
      check(codes_of(b) == std::vector<std::string>{"E-ASSOCIATION-REF-UNKNOWN", "E-KEY-DUPLICATE"} &&
                d.find("consequent \"Z\" of AssociationRule 2 names no Itemset of the model") != std::string::npos &&
                d.find("AssociationRules 2 and 3 name id \"2\" twice (rule 2 has no id: its position)") !=
                    std::string::npos,
            "association-messages", id_rule + "\n" + d);
    }
  }

  // ---- P6.54 (B127, D102): a link normalizationMethod on a categorical
  // target with more than two RegressionTables is "classification other any
  // ERROR": a load error since P6.56, decision (23a) (it was a warning).
  {
    const std::string link_rule =
        "Regression.html, Valid combinations: \"classification with an ordinal target logit, probit, cauchit, "
        "cloglog, loglog, none >1\"; \"classification with a binary target logit, probit, cauchit, cloglog, "
        "loglog 2\"; \"classification other any ERROR\"";
    // optype: the DataField's; target: the MiningField's optype attribute,
    // if any; tables: the targetCategory of each RegressionTable.
    const auto model = [](const std::string& method, const std::string& optype, const std::string& target_optype,
                          const std::vector<std::string>& tables) {
      std::string body;
      for (const auto& t : tables)
        body += "<RegressionTable intercept=\"0\" targetCategory=\"" + t +
                "\"><NumericPredictor name=\"x\" coefficient=\"1\"/></RegressionTable>";
      return pmml(field("x", "double") +
                      field("y", "string", optype, "<Value value=\"a\"/><Value value=\"b\"/><Value value=\"c\"/>"),
                  "<RegressionModel functionName=\"classification\" normalizationMethod=\"" + method +
                      "\">\n<MiningSchema>" + mf("x") +
                      mf("y", "usageType=\"target\"" +
                                  (target_optype.empty() ? std::string() : " optype=\"" + target_optype + "\"")) +
                      "</MiningSchema>\n" + body + "\n</RegressionModel>\n");
    };
    const std::vector<std::string> three{"a", "b", "c"}, two{"a", "b"};
    for (const char* m : {"logit", "probit", "cloglog", "loglog", "cauchit"}) {
      expect(std::string("link-categorical-3-") + m, link_rule, model(m, "categorical", "", three),
             {"E-NORMALIZATION-LINK-CATEGORICAL"});
      expect(std::string("link-ordinal-3-") + m, link_rule, model(m, "ordinal", "", three), {});
      expect(std::string("link-categorical-2-") + m, link_rule, model(m, "categorical", "", two), {});
    }
    // The optype in the model's scope decides: a MiningField optype
    // overrides the DataField's (MiningSchema.html).
    expect("link-miningfield-ordinal", link_rule, model("logit", "categorical", "ordinal", three), {});
    expect("link-miningfield-categorical", link_rule, model("logit", "ordinal", "categorical", three),
           {"E-NORMALIZATION-LINK-CATEGORICAL"});
    // The methods the table gives a categorical target: no warning.
    for (const char* m : {"softmax", "simplemax", "none"})
      expect(std::string("link-categorical-3-") + m, link_rule, model(m, "categorical", "", three), {});
    // none on an ordinal target, two tables included: a valid row (D100, D101).
    expect("none-ordinal-2", link_rule, model("none", "ordinal", "", two), {});
    {
      const Binder b(model("probit", "categorical", "", three));
      const auto& all = b.diagnostics().all();
      check(all.size() == 1 &&
                all[0].message.find("normalizationMethod=\"probit\" with 3 RegressionTables and a target that is "
                                    "not ordinal") != std::string::npos,
            "link-categorical-message", link_rule + "\n" + dump(b));
    }
    // Design item P6.59 (decision (24b), B136): a segment RegressionModel's
    // target is ordinal by its own target MiningField's optype, else its
    // DataField's (bind::target_data_optype, the engine's reading and JPMML
    // 1.7.7's); the enclosing MiningModel's MiningField optype does not apply.
    // df: the DataField's optype; outer, inner: the MiningModel's and the
    // segment's target MiningField optype attribute, if any.
    const auto segment = [](const std::string& method, const std::string& df, const std::string& outer,
                            const std::string& inner) {
      const auto opt = [](const std::string& o) { return o.empty() ? std::string() : " optype=\"" + o + "\""; };
      std::string body;
      for (const char* t : {"a", "b", "c"})
        body += std::string("<RegressionTable intercept=\"0\" targetCategory=\"") + t +
                "\"><NumericPredictor name=\"x\" coefficient=\"1\"/></RegressionTable>";
      return pmml(field("x", "double") +
                      field("y", "string", df, "<Value value=\"a\"/><Value value=\"b\"/><Value value=\"c\"/>"),
                  "<MiningModel functionName=\"classification\">\n<MiningSchema>" + mf("x") +
                      mf("y", "usageType=\"target\"" + opt(outer)) +
                      "</MiningSchema>\n<Segmentation multipleModelMethod=\"selectFirst\"><Segment><True/>"
                      "<RegressionModel functionName=\"classification\" normalizationMethod=\"" +
                      method + "\">\n<MiningSchema>" + mf("x") + mf("y", "usageType=\"target\"" + opt(inner)) +
                      "</MiningSchema>\n" + body + "\n</RegressionModel></Segment></Segmentation></MiningModel>\n");
    };
    const std::string seg_rule = link_rule +
                                 "; MiningSchema.html, optype: \"The attribute value overrides the "
                                 "corresponding value in the DataField\" (P6.59, decision (24b))";
    expect("link-segment-ordinal-datafield-outer-categorical", seg_rule, segment("logit", "ordinal", "categorical", ""),
           {});
    expect("link-segment-categorical-datafield-outer-ordinal", seg_rule, segment("logit", "categorical", "ordinal", ""),
           {"E-NORMALIZATION-LINK-CATEGORICAL"});
    expect("link-segment-own-ordinal", seg_rule, segment("probit", "categorical", "categorical", "ordinal"), {});
    expect("link-segment-own-categorical", seg_rule, segment("probit", "ordinal", "ordinal", "categorical"),
           {"E-NORMALIZATION-LINK-CATEGORICAL"});
    expect("link-segment-datafield-ordinal", seg_rule, segment("cloglog", "ordinal", "", ""), {});
    expect("link-segment-datafield-categorical", seg_rule, segment("cloglog", "categorical", "", ""),
           {"E-NORMALIZATION-LINK-CATEGORICAL"});
    // A segment target that names no DataField (a DerivedField of the
    // MiningModel) keeps the optype of its scope, the DerivedField's (P6.59
    // choice (a)): the engine has none for it.
    const auto derived_target = [](const std::string& optype) {
      std::string body;
      for (const char* t : {"a", "b", "c"})
        body += std::string("<RegressionTable intercept=\"0\" targetCategory=\"") + t +
                "\"><NumericPredictor name=\"x\" coefficient=\"1\"/></RegressionTable>";
      return pmml(
          field("x", "double") +
              field("y", "string", "categorical", "<Value value=\"a\"/><Value value=\"b\"/><Value value=\"c\"/>"),
          "<MiningModel functionName=\"classification\">\n<MiningSchema>" + mf("x") + mf("y", "usageType=\"target\"") +
              "</MiningSchema>\n" + lt(derived("d", "string", ref("y"), optype)) +
              "<Segmentation multipleModelMethod=\"selectFirst\"><Segment><True/>"
              "<RegressionModel functionName=\"classification\" normalizationMethod=\"logit\">\n<MiningSchema>" +
              mf("x") + mf("d", "usageType=\"target\"") + "</MiningSchema>\n" + body +
              "\n</RegressionModel></Segment></Segmentation></MiningModel>\n");
    };
    expect("link-segment-derived-ordinal", seg_rule, derived_target("ordinal"), {});
    expect("link-segment-derived-categorical", seg_rule, derived_target("categorical"),
           {"E-NORMALIZATION-LINK-CATEGORICAL"});
  }

  // ---- types and layout (§3.1, §3.3)
  {
    const Binder b(pmml(kNum, regression(kMining, "<Output><OutputField name=\"o\" feature=\"transformedValue\">" +
                                                      call("+", ref("i") + constant("1")) + "</OutputField></Output>" +
                                                      lt(derived("a", "float", ref("later")) +
                                                         derived("later", "integer", ref("i"))))));
    const auto* a = b.find("RegressionModel \"m\"", "a");
    const auto* later = b.find("RegressionModel \"m\"", "later");
    const auto* o = b.find("RegressionModel \"m\"", "o");
    check(a && a->type.type == cpmml::types::TypeId::Float, "DerivedField type is its dataType",
          "§3.4: DerivedField dataType=X -> X");
    check(later && later->type.type == cpmml::types::TypeId::Integer && a && !a->reads.empty() &&
              a->reads.front() == later,
          "forward reference resolved to the later declaration with its type", "§3.5 two-phase binding (L3)");
    check(o && o->type.type == cpmml::types::TypeId::Integer, "OutputField without dataType typed by its expression",
          "§3.4 OutputField: \"inferred ... when absent\"; + of integers is integer (§2.5)");
    const auto* mx = b.find("RegressionModel \"m\"", "x");
    check(mx && b.layout().slots[mx->slot].alias_of == mx->source->slot,
          "a MiningField without treatment is an alias of its DataField's slot", "§3.2 Aliasing");
  }
  {
    const Binder b(
        pmml(kNum, regression(mf("x") + mf("i", "missingValueReplacement=\"2.5\"") + mf("y", "usageType=\"target\""))));
    const auto* mi = b.find("RegressionModel \"m\"", "i");
    check(mi && mi->type.type == cpmml::types::TypeId::Double, "slot widened to double", "§3.4 / N3 slot widening");
    check(mi && b.layout().slots[mi->slot].alias_of == mi->slot, "a treated MiningField has its own slot",
          "§3.2 Aliasing: a replacement is a step");
  }
  {
    // Line numbers: the diagnostic names the element's line.
    const std::string doc =
        pmml(kNum, tree(kTree, "\n<SimplePredicate field=\"i\" operator=\"equal\" value=\"abc\"/>"));
    const Binder b(doc);
    std::uint32_t want = 1;
    const std::size_t at = doc.find("<SimplePredicate");
    for (std::size_t k = 0; k < at; k++) want += doc[k] == '\n';
    check(b.diagnostics().all().size() == 1 && b.diagnostics().all()[0].line == want &&
              b.diagnostics().all()[0].model == "TreeModel \"t\"",
          "a diagnostic carries the element's line and the enclosing model", "§3.6: code, message, line");
  }
  // P6.50 (B129): the aggregating methods combine one target's predictions
  // (MultipleModels.html: "For the first seven combination methods the
  // models in all segments must have the same target variable"); segments
  // whose target MiningFields name different fields are a load error there
  // (P6.56, decision (23a); it was a warning), nowhere else: selectFirst,
  // selectAll and modelChain give each target the predictions of the
  // segments that predict it.
  {
    const std::string dict = field("x", "double") + field("y", "double") + field("z", "double");
    const auto seg = [](const std::string& target) {
      return "<Segment><True/>" +
             regression(mf("x") + (target.empty() ? std::string() : mf(target, "usageType=\"target\"")), "",
                        "s" + target) +
             "</Segment>";
    };
    const auto mm = [&](const std::string& method, const std::string& targets, const std::string& segments) {
      return pmml(dict, "<MiningModel functionName=\"regression\"><MiningSchema>" + mf("x") + targets +
                            "</MiningSchema>\n<Segmentation multipleModelMethod=\"" + method + "\">" + segments +
                            "</Segmentation></MiningModel>\n");
    };
    const std::string rule = "MultipleModels.html: the first seven methods need \"the same target variable\" (P6.50)";
    // z listed, not as a target, where the MiningModel has the one target y.
    const std::string y = mf("y", "usageType=\"target\"") + mf("z", "usageType=\"supplementary\"");
    const std::string y_z = mf("y", "usageType=\"target\"") + mf("z", "usageType=\"target\"");
    for (const char* method : {"sum", "average", "majorityVote", "weightedMedian", "max"})
      expect(std::string("segment-targets-differ-") + method, rule, mm(method, y, seg("y") + seg("z")),
             {"E-SEGMENT-TARGETS-DIFFER"});
    expect("segment-targets-differ-two-targets", rule, mm("sum", y_z, seg("y") + seg("z") + seg("z")),
           {"E-SEGMENT-TARGETS-DIFFER"});
    expect("segment-targets-same", rule, mm("sum", y, seg("y") + seg("y")), {});
    // A segment without a target MiningField predicts the MiningModel's target.
    expect("segment-targets-one-undeclared", rule, mm("sum", y, seg("") + seg("z")), {});
    for (const char* method : {"selectFirst", "selectAll", "modelChain"})
      expect(std::string("segment-targets-several-") + method, rule, mm(method, y_z, seg("y") + seg("z")), {});
    {
      const Binder b(mm("weightedSum", y, seg("y") + seg("z")));
      const std::string message = b.diagnostics().all().empty() ? "" : b.diagnostics().all()[0].message;
      check(message.find("\"y\" (Segment #1) and \"z\" (Segment #2), under multipleModelMethod=\"weightedSum\"") !=
                std::string::npos,
            "segment-targets-differ-message", rule + "\n    got: " + message);
      // sum and weightedSum are not among "the first seven": the message
      // quotes the sentence that covers them.
      check(message.find("The first six methods are applied to the predicted values of all models") !=
                    std::string::npos &&
                message.find("first seven") == std::string::npos,
            "segment-targets-differ-message-sum", rule + "\n    got: " + message);
    }
    {
      const Binder b(mm("average", y, seg("y") + seg("z")));
      const std::string message = b.diagnostics().all().empty() ? "" : b.diagnostics().all()[0].message;
      check(message.find("For the first seven combination methods the models in all segments must have the same "
                         "target variable") != std::string::npos,
            "segment-targets-differ-message-average", rule + "\n    got: " + message);
    }
  }
  // Design item P6.57 (decision (23c), B133): a MiningModel's own Target of
  // one of its other targets applies to that target's prediction, so it is
  // no longer W-TARGET-IGNORED (P6.50 choice (c)); a Target naming a field
  // the MiningModel does not predict still is (P6.42 (16a)); one the engine
  // cannot build is refused as the model target's is (P6.59, decisions (24c)
  // and (24d); P6.57 left it unapplied). (B135, decision (23d)) a selectAll
  // MiningModel's applied Target that transforms a predicted value gets
  // W-TARGET-COLLECTION: its collections are not transformed.
  {
    const std::string dict = field("x", "double") + field("y", "double") + field("z", "double") + field("w", "double");
    const auto seg = [](const std::string& target) {
      return "<Segment><True/>" + regression(mf("x") + mf(target, "usageType=\"target\""), "", "s" + target) +
             "</Segment>";
    };
    const auto mm = [&](const std::string& method, const std::string& targets) {
      return pmml(dict, "<MiningModel functionName=\"regression\"><MiningSchema>" + mf("x") + mf("w") +
                            mf("y", "usageType=\"target\"") + mf("z", "usageType=\"target\"") +
                            "</MiningSchema>\n<Targets>" + targets +
                            "</Targets>\n<Segmentation multipleModelMethod=\"" + method + "\">" + seg("y") + seg("z") +
                            "</Segmentation></MiningModel>\n");
    };
    const std::string rule = "Targets.html: a Target describes the field it names (P6.57, decision (23c))";
    for (const char* method : {"selectFirst", "modelChain"}) {
      expect(std::string("mining-second-target-applied-") + method, rule,
             mm(method, "<Target field=\"z\" rescaleFactor=\"2\"><TargetValue defaultValue=\"7\"/></Target>"), {});
      expect(std::string("mining-both-targets-applied-") + method, rule,
             mm(method, "<Target field=\"y\" rescaleFactor=\"2\"/><Target field=\"z\" rescaleConstant=\"1\"/>"), {});
    }
    expect("mining-target-of-input-ignored", rule, mm("selectFirst", "<Target field=\"w\" rescaleFactor=\"2\"/>"),
           {"W-TARGET-IGNORED"});
    // P6.59 (decisions (24c), (24d)): a Target of z that the engine's Target
    // constructor refuses is applied as the model target's is, so the
    // document is refused at load as the model target's Target is (the
    // constructor's load error, not the binder's): no W-TARGET-IGNORED, and
    // the report has the diagnostics the model target's Target has.
    const std::string frule = rule + "; P6.59, decisions (24c), (24d): as the model target's Target";
    expect("mining-second-target-malformed-applied", frule,
           mm("selectFirst", "<Target field=\"z\" castInteger=\"bogus\"/>"), {"E-ENUM"});
    expect("mining-first-target-malformed-applied", frule,
           mm("selectFirst", "<Target field=\"y\" castInteger=\"bogus\"/>"), {"E-ENUM"});
    for (const char* f : {"y", "z"})
      expect(std::string("mining-target-min-malformed-") + f, frule,
             mm("selectFirst", std::string("<Target field=\"") + f + "\" min=\"abc\"/>"), {"E-ATTRIBUTE-MALFORMED"});
    // P6.60 (decision (25)): the engine refuses it (E-KEY-DUPLICATE, (24c)),
    // and the report shows it, as for the model target's Target; a Target of
    // a field the MiningModel does not predict is not built.
    for (const char* f : {"y", "z"})
      expect(std::string("mining-target-class-twice-applied-") + f, frule,
             mm("selectFirst",
                std::string("<Target field=\"") + f + "\"><TargetValue value=\"1\" priorProbability=\"0.5\"/>"
                "<TargetValue value=\"1.0\" priorProbability=\"0.5\"/></Target>"),
             {"E-KEY-DUPLICATE"});
    expect("mining-second-target-zero-twice-applied", frule,
           mm("modelChain",
              "<Target field=\"z\"><TargetValue value=\"0\" priorProbability=\"0.5\"/>"
              "<TargetValue value=\"-0.0\" priorProbability=\"0.5\"/></Target>"),
           {"E-KEY-DUPLICATE"});
    expect("mining-ignored-target-class-twice", frule,
           mm("selectFirst",
              "<Target field=\"w\"><TargetValue value=\"1\" priorProbability=\"0.5\"/>"
              "<TargetValue value=\"1.0\" priorProbability=\"0.5\"/></Target>"),
           {"W-TARGET-IGNORED"});
    const std::string crule = "MultipleModels.html selectAll: a collection is no predicted value (P6.57, B135)";
    expect("target-collection-rescale", crule, mm("selectAll", "<Target field=\"y\" rescaleFactor=\"2\"/>"),
           {"W-TARGET-COLLECTION"});
    expect("target-collection-second-target", crule, mm("selectAll", "<Target field=\"z\" min=\"0\"/>"),
           {"W-TARGET-COLLECTION"});
    expect("target-collection-default-only", crule,
           mm("selectAll", "<Target field=\"y\"><TargetValue defaultValue=\"7\"/></Target>"), {});
    expect("target-collection-ignored-target", crule, mm("selectAll", "<Target field=\"w\" min=\"0\"/>"),
           {"W-TARGET-IGNORED"});
    expect(
        "target-collection-display", crule,
        pmml(field("x", "double") + field("c", "string", "categorical"),
             "<MiningModel functionName=\"classification\"><MiningSchema>" + mf("x") + mf("c", "usageType=\"target\"") +
                 "</MiningSchema>\n<Targets><Target field=\"c\"><TargetValue value=\"a\" displayValue=\"A\" "
                 "priorProbability=\"1\"/></Target></Targets>\n<Segmentation multipleModelMethod=\"selectAll\">"
                 "<Segment><True/>" +
                 tree(mf("x"), "<True/>") + "</Segment></Segmentation></MiningModel>\n"),
        {"W-TARGET-COLLECTION"});
  }
  // Design item P6.58 (decision (23b), B131): an unprefixed attribute that
  // pmml-4-4.xsd does not declare on Target (it declares field, optype,
  // castInteger, min, max, rescaleConstant, rescaleFactor) gets
  // W-TARGET-ATTRIBUTE-UNDECLARED, one per attribute; a prefixed attribute
  // (never a PMML attribute, P6.49 choice (f)) and xmlns do not. Limited to
  // Target: TargetValue and Targets are not checked.
  {
    const auto doc = [](const std::string& target) {
      return pmml(field("x", "double") + field("y", "double"),
                  regression(mf("x") + mf("y", "usageType=\"target\""), "<Targets>" + target + "</Targets>\n"));
    };
    const std::string rule =
        "pmml-4-4.xsd Target: field, optype, castInteger, min, max, rescaleConstant, "
        "rescaleFactor (P6.58, B131)";
    const std::string all = "W-TARGET-ATTRIBUTE-UNDECLARED";
    expect("target-attribute-declared", rule,
           doc("<Target field=\"y\" optype=\"continuous\" castInteger=\"round\" min=\"0\" max=\"9\" "
               "rescaleConstant=\"1\" rescaleFactor=\"2\"/>"),
           {});
    expect("target-attribute-default-value", rule, doc("<Target field=\"y\" defaultValue=\"99\"/>"), {all});
    expect("target-attribute-three", rule,
           doc("<Target field=\"y\" defaultValue=\"99\" priorProbability=\"0.5\" displayValue=\"q\"/>"),
           {all, all, all});
    expect("target-attribute-other", rule, doc("<Target field=\"y\" scale=\"2\"/>"), {all});
    expect("target-attribute-prefixed", rule,
           doc("<Target xmlns:e=\"urn:e\" field=\"y\" e:defaultValue=\"99\" e:note=\"n\"/>"), {});
    expect("target-attribute-xmlns", rule, doc("<Target xmlns=\"http://www.dmg.org/PMML-4_4\" field=\"y\"/>"), {});
    expect("target-attribute-target-value-unchecked", rule,
           doc("<Target field=\"y\"><TargetValue defaultValue=\"7\" note=\"n\"/></Target>"), {});
    expect("target-attribute-targets-unchecked", rule,
           pmml(field("x", "double") + field("y", "double"),
                regression(mf("x") + mf("y", "usageType=\"target\""),
                           "<Targets note=\"n\"><Target field=\"y\"/></Targets>\n")),
           {});
    expect("target-attribute-ignored-target", rule, doc("<Target field=\"x\" defaultValue=\"1\"/>"),
           {"W-TARGET-IGNORED", all});
    {
      const Binder b(doc("<Target field=\"y\" defaultValue=\"99\" scale=\"2\"/>"));
      std::vector<std::string> messages;
      for (const Diagnostic& d : b.diagnostics().all())
        if (d.code == std::string_view(all)) messages.push_back(d.message);
      check(messages.size() == 2 &&
                messages[0].find("its attribute defaultValue=\"99\" is not an attribute of Target (pmml-4-4.xsd "
                                 "declares field, optype, castInteger, min, max, rescaleConstant and "
                                 "rescaleFactor); defaultValue is an attribute of TargetValue") != std::string::npos &&
                messages[1].find("its attribute scale=\"2\"") != std::string::npos &&
                messages[1].find("TargetValue") == std::string::npos,
            "target-attribute-message", rule + "\n    got: " + (messages.empty() ? std::string() : messages[0]));
    }
  }
}

// ---------------------------------------------------------------- Load mode (P2.1)
// The binder the engine runs at load: declarations and transformation bodies,
// no model bodies; the engine resolves a model body's names with lookup().
struct Loaded {
  std::string text;
  pugi::xml_document doc;
  std::unique_ptr<Binder> binder;
  explicit Loaded(std::string t) : text(std::move(t)) {
    doc.load_buffer(text.data(), text.size());
    binder = std::make_unique<Binder>(doc.child("PMML"), text, Binder::Mode::Load);
  }
  pugi::xml_node node(const char* xpath) const { return doc.select_node(xpath).node(); }
  const cpmml::bind::Binding* lookup(const char* xpath, const char* name) const {
    return binder->lookup(node(xpath), name);
  }
};

void load_cases() {
  using cpmml::bind::Origin;
  using cpmml::types::TypeId;
  const char* rule = "FieldScope.html, §3.2 lookup order; §3.5 two-phase declarations";
  {
    // A TreeModel whose LocalTransformations field x reads w, declared after
    // it (B12), and whose predicates test both.
    const Loaded l(pmml(kNum, "<TreeModel modelName=\"t\" functionName=\"classification\">\n<MiningSchema>" + kTree +
                                  "<MiningField name=\"c\" usageType=\"target\"/></MiningSchema>\n<Output>"
                                  "<OutputField name=\"o\" dataType=\"string\" feature=\"predictedValue\"/>"
                                  "<OutputField name=\"o2\" dataType=\"string\" feature=\"transformedValue\">" +
                                  ref("o") + "</OutputField></Output>" +
                                  lt(derived("xx", "double",
                                             "<MapValues outputColumn=\"v\" dataType=\"double\">"
                                             "<FieldColumnPair field=\"w\" column=\"k\"/><InlineTable><row><k>3</k>"
                                             "<v>1</v></row></InlineTable></MapValues>") +
                                     derived("w", "integer", ref("i"))) +
                                  "<Node score=\"a\"><True/><Node score=\"a\"><SimplePredicate field=\"xx\" "
                                  "operator=\"equal\" value=\"1\"/></Node><Node score=\"b\"><SimplePredicate "
                                  "field=\"nope\" operator=\"equal\" value=\"1\"/></Node></Node>\n</TreeModel>\n"));
    const auto* w = l.lookup("//FieldColumnPair", "w");
    check(w && w->origin == Origin::DerivedField && w->type.type == TypeId::Integer,
          "Load: a forward FieldColumnPair reference has the later field's declared type (B12)", rule);
    const auto* xx = l.lookup("//SimplePredicate", "xx");
    check(xx && xx->origin == Origin::DerivedField && xx->type.type == TypeId::Double,
          "Load: a predicate resolves to M's LocalTransformations (step 2)", rule);
    const auto* i = l.lookup("//SimplePredicate", "i");
    // Load mode keeps no FrameLayout: a pass-through MiningField is its source.
    check(i && i->origin == Origin::DataField && i->name == "i" && i->type.type == TypeId::Integer,
          "Load: a pass-through MiningField resolves to its DataField, with its type (step 4)", rule);
    check(l.lookup("//OutputField[@name='o2']/FieldRef", "o") != nullptr &&
              l.lookup("//OutputField[@name='o2']/FieldRef", "o")->origin == Origin::OutputField,
          "Load: inside the Output, OutputFields are visible (step 1)", rule);
    check(l.lookup("//SimplePredicate", "o") == nullptr, "Load: outside the Output, OutputFields are not (step 1)",
          rule);
    check(l.lookup("//SimplePredicate", "nope") == nullptr, "Load: a name declared nowhere resolves to nothing", rule);
    check(l.binder->diagnostics().count(cpmml::bind::Severity::Error) == 0,
          "Load: the model body is not bound (the engine resolves its names)", "P2.1 Load mode");
    // Report mode binds the body, and the unresolved predicate is an error.
    check(Binder(l.text).diagnostics().count(cpmml::bind::Severity::Error) == 1,
          "Report: the model body is bound (E-SCOPE-UNRESOLVED for \"nope\")", "§3.7 report mode");
  }
  {
    // TD definitions: a forward reference to a later TD field; a DataField.
    const Loaded l(pmml(
        kNum + field("z", "double"),
        td(derived("a", "double", "<NormDiscrete field=\"b2\" value=\"3\"/>") + derived("b2", "integer", ref("i"))) +
            regression(kMining + mf("z"), lt(derived("e", "double", ref("a"))))));
    const auto* b2 = l.lookup("//NormDiscrete", "b2");
    check(b2 && b2->origin == Origin::DerivedField && b2->type.type == TypeId::Integer,
          "Load: a TD forward reference has the later TD field's type (B12)", rule);
    check(l.lookup("//TransformationDictionary/DerivedField", "z") &&
              l.lookup("//TransformationDictionary/DerivedField", "z")->origin == Origin::DataField,
          "Load: TD definitions read DataFields", rule);
    check(l.lookup("//TransformationDictionary/DerivedField", "e") == nullptr,
          "Load: TD definitions do not see a model's LocalTransformations", rule);
    const auto* a = l.lookup("//LocalTransformations/DerivedField", "a");
    check(a && a->origin == Origin::DerivedField && a->container == cpmml::bind::Container::TransformationDictionary,
          "Load: a model reads TD DerivedFields (step 3)", rule);
  }
  {
    // Segments: a segment predicate is evaluated in M; a child's names in the
    // child; an implicit pass-through reaches the DataField (Q3).
    const Loaded l(
        pmml(kNum + field("z", "double"),
             "<MiningModel functionName=\"regression\"><MiningSchema>" + kMining +
                 "</MiningSchema><Segmentation multipleModelMethod=\"sum\"><Segment id=\"1\">"
                 "<SimplePredicate field=\"x\" operator=\"greaterThan\" value=\"0\"/>" +
                 regression(mf("i") + mf("y", "usageType=\"target\""), lt(derived("x", "integer", ref("i")))) +
                 "</Segment></Segmentation></MiningModel>\n"));
    const auto* seg = l.lookup("//Segment/SimplePredicate", "x");
    check(seg && seg->origin == Origin::DataField && seg->type.type == TypeId::Double,
          "Load: a Segment predicate resolves in the MiningModel (§3.2 \"Segment predicates evaluated in M\")", rule);
    const auto* inner = l.lookup("//Segment/RegressionModel/RegressionTable", "x");
    check(inner && inner->origin == Origin::DerivedField && inner->type.type == TypeId::Integer,
          "Load: a segment's model body resolves in the segment's scope", rule);
    const auto* z = l.lookup("//Segment/RegressionModel/RegressionTable", "z");
    check(z && z->origin == Origin::DataField, "Load: an implicit pass-through reaches the DataField (Q3)", rule);
  }
  {
    // A MiningField whose treatment changes its type (§3.4 slot widening) is
    // declared, and so is the target: Load mode maps only pass-throughs.
    const Loaded l(
        pmml(kNum, regression(mf("x") + mf("i", "missingValueReplacement=\"2.5\"") + mf("y", "usageType=\"target\""),
                              lt(derived("d", "double", ref("i"))))));
    const auto* i = l.lookup("//LocalTransformations/DerivedField", "i");
    check(i && i->origin == Origin::MiningField && i->type.type == TypeId::Double,
          "Load: a MiningField whose replacement widens it is its own binding, of type double", "§3.4 / N3");
    const auto* y = l.lookup("//LocalTransformations/DerivedField", "y");
    check(y && y->origin == Origin::MiningField && y->target_usage, "Load: the target MiningField is declared",
          "Targets.html / §3.2");
  }
  {
    // Load errors of names and scopes are still found: a cycle, an unresolved
    // TD reference.
    const Loaded l(
        pmml(kNum, td(derived("a", "double", ref("nope"))) +
                       regression(kMining, lt(derived("p", "double", ref("q")) + derived("q", "double", ref("p"))))));
    std::vector<std::string> codes;
    for (const Diagnostic& d : l.binder->diagnostics().all())
      if (d.severity == cpmml::bind::Severity::Error) codes.emplace_back(d.code);
    std::sort(codes.begin(), codes.end());
    check(codes == std::vector<std::string>{"E-CYCLE", "E-SCOPE-UNRESOLVED"},
          "Load: E-SCOPE-UNRESOLVED in a TD body and E-CYCLE in LocalTransformations",
          "FieldScope.html: \"circular references ... are not valid PMML\"");
  }
}

// ---------------------------------------------------------------- the baseline
bool read_document(const fs::path& path, std::string& out) {
  if (path.extension() == ".zip") {
    mz_zip_archive zip;
    std::memset(&zip, 0, sizeof(zip));
    if (!mz_zip_reader_init_file(&zip, path.string().c_str(), 0)) return false;
    std::size_t size = 0;
    void* p = mz_zip_reader_extract_to_heap(&zip, 0, &size, 0);
    mz_zip_reader_end(&zip);
    if (!p) return false;
    out.assign(static_cast<const char*>(p), size);
    mz_free(p);
    return true;
  }
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  std::ostringstream s;
  s << in.rdbuf();
  out = s.str();
  return true;
}

std::vector<std::string> baseline_lines(const fs::path& root, std::map<std::string, std::size_t>& per_code,
                                        std::size_t& documents) {
  std::vector<fs::path> files;
  for (const char* dir : {"test/data/model", "benchmark/data/model", "test/data/pending/model"}) {
    const fs::path d = root / dir;
    if (!fs::exists(d)) continue;
    for (const auto& e : fs::directory_iterator(d)) {
      const auto ext = e.path().extension();
      if (ext == ".zip" || ext == ".xml" || ext == ".pmml") files.push_back(e.path());
    }
  }
  std::sort(files.begin(), files.end());
  std::vector<std::string> lines;
  for (const fs::path& f : files) {
    const std::string rel = fs::relative(f, root).generic_string();
    std::string text;
    documents++;
    if (!read_document(f, text)) {
      lines.push_back(rel + ":0\tE-READ\t1\t\tthe file cannot be read");
      continue;
    }
    const Binder b(text);
    // Identical diagnostics within a document: one line, with the count.
    struct Group {
      std::uint32_t line;
      std::string code, message, model;
      std::size_t count;
      std::size_t models;
      std::string last_model;
    };
    std::map<std::pair<std::string, std::string>, Group> groups;
    for (const Diagnostic& d : b.diagnostics().all()) {
      per_code[std::string(d.code)]++;
      auto key = std::make_pair(std::string(d.code), d.message);
      auto it = groups.find(key);
      if (it == groups.end()) {
        groups.emplace(key, Group{d.line, std::string(d.code), d.message, d.model, 1, 1, d.model});
      } else {
        it->second.count++;
        if (d.model != it->second.last_model) it->second.models++;
        it->second.last_model = d.model;
        it->second.line = std::min(it->second.line, d.line);
      }
    }
    std::vector<Group> sorted;
    for (auto& [k, g] : groups) sorted.push_back(g);
    std::sort(sorted.begin(), sorted.end(), [](const Group& a, const Group& b) {
      return std::tie(a.line, a.code, a.message) < std::tie(b.line, b.code, b.message);
    });
    for (const Group& g : sorted) {
      std::string model = g.model;
      if (g.models > 1) model += " (+" + std::to_string(g.models - 1) + " more)";
      lines.push_back(rel + ":" + std::to_string(g.line) + "\t" + g.code + "\t" + std::to_string(g.count) + "\t" +
                      model + "\t" + g.message);
    }
  }
  return lines;
}

int run_baseline(const fs::path& root, bool update) {
  std::map<std::string, std::size_t> per_code;
  std::size_t documents = 0;
  const std::vector<std::string> lines = baseline_lines(root, per_code, documents);
  std::vector<std::string> out;
  out.push_back("# Binder report-mode baseline (test/bind_report.cc, docs/design/typed-core.md §3.7).");
  out.push_back("# Regenerate with: bind_report.exe <source-dir> --update");
  out.push_back("# documents: " + std::to_string(documents));
  for (const auto& [code, n] : per_code) out.push_back("# " + code + ": " + std::to_string(n));
  out.insert(out.end(), lines.begin(), lines.end());

  const fs::path baseline = root / "test/data/bind_baseline.txt";
  if (update) {
    std::ofstream f(baseline, std::ios::binary);
    for (const auto& l : out) f << l << "\n";
    std::cout << "wrote " << baseline.string() << " (" << lines.size() << " lines, " << documents << " documents)\n";
    return 0;
  }
  std::ifstream f(baseline, std::ios::binary);
  if (!f) {
    std::cerr << "FAILED: no baseline " << baseline.string() << " (run with --update)\n";
    return 1;
  }
  std::vector<std::string> expected;
  for (std::string l; std::getline(f, l);) expected.push_back(l);
  if (expected == out) {
    std::cout << "baseline matches: " << documents << " documents, " << lines.size() << " lines\n";
    return 0;
  }
  std::vector<std::string> a = expected, b = out;
  std::sort(a.begin(), a.end());
  std::sort(b.begin(), b.end());
  std::vector<std::string> gone, added;
  std::set_difference(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(gone));
  std::set_difference(b.begin(), b.end(), a.begin(), a.end(), std::back_inserter(added));
  std::cerr << "FAILED: the diagnostics differ from " << baseline.string() << " (" << gone.size() << " lines gone, "
            << added.size() << " new)\n";
  std::size_t shown = 0;
  for (const auto& l : gone)
    if (shown++ < 40) std::cerr << "  - " << l << "\n";
  shown = 0;
  for (const auto& l : added)
    if (shown++ < 40) std::cerr << "  + " << l << "\n";
  return 1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: bind_report.exe <source-dir> [--update]\n";
    return 2;
  }
  const fs::path root = argv[1];
  const bool update = argc > 2 && std::string(argv[2]) == "--update";
  rule_cases();
  load_cases();
  std::cout << checks - failures << "/" << checks << " rule checks passed\n";
  const int baseline = run_baseline(root, update);
  return (failures || baseline) ? 1 : 0;
}
