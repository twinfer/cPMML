
/*******************************************************************************
 * Copyright 2019 AMADEUS. All rights reserved.
 * Author: Paolo Iannino
 *******************************************************************************/

#include "cPMML.h"
#include "core/internal_evaluator.h"
#include "core/internal_score.h"
#include "core/modelbuilder.h"
#include "utils/csvreader.h"
#include "utils/utils.h"

namespace cpmml {
Model::Model(const std::string& model_filepath) : evaluator(ModelBuilder::build(model_filepath, false)) {}

Model::Model(const std::string& model_filepath, const bool zipped = false)
    : evaluator(ModelBuilder::build(model_filepath, zipped)) {}

Model::Model(Loaded, std::shared_ptr<InternalEvaluator> loaded) : evaluator(std::move(loaded)) {}

// The factories read the document's bytes from memory or a stream and hand
// them to the load the path constructors use (ModelBuilder::build, P6.47).
Model Model::from_buffer(const char* data, const std::size_t size) {
  return Model(Loaded{}, ModelBuilder::build(data, size));
}

Model Model::from_buffer(const std::string_view bytes) { return from_buffer(bytes.data(), bytes.size()); }

Model Model::from_stream(std::istream& in) { return Model(Loaded{}, ModelBuilder::build(in)); }

// Model is default-constructible and its default holds no evaluator. Unlike
// Result there is no sensible empty answer here — a model that was never loaded
// cannot score, validate, or name anything — so say so rather than dereference
// null. InvalidValueException is the existing type for "this object cannot
// answer that", and it inherits cpmml::Exception, so callers already catching
// the library's base type keep working.
static InternalEvaluator& require(const std::shared_ptr<InternalEvaluator>& evaluator, const char* operation) {
  if (!evaluator)
    throw cpmml::InvalidValueException(std::string("cannot ") + operation +
                                       ": Model was default-constructed and holds no PMML document");
  return *evaluator;
}

Result Model::evaluate(const Input& arguments) const {
  const InternalEvaluator& loaded = require(evaluator, "evaluate");
  std::shared_ptr<InternalScore> score = loaded.evaluate(arguments);
  // P6.48: the model's target names, for Result::targets() and target():
  // a pointer to the evaluator's interned list (InternalScore::target_names),
  // no reference count shared by the threads that score.
  if (score) score->target_names = loaded.target_names;
  return Result(score);
}

std::vector<std::string> Model::target_names() const { return *require(evaluator, "read target_names").target_names; }

bool Model::validate(const Input& arguments) const {
  return require(evaluator, "validate").validate(arguments);
}

std::string Model::output_name() const { return require(evaluator, "read output_name").output_name(); }

std::vector<std::string> Model::output_names() const {
  return require(evaluator, "read output_names").output_names();
}

std::string Model::mining_function() const {
  return require(evaluator, "read mining_function").mining_function_name();
}
}  // namespace cpmml
