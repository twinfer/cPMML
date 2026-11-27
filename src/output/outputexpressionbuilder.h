/*******************************************************************************

 * Copyright 2019 AMADEUS. All rights reserved.

 * Author: Paolo Iannino

 *******************************************************************************/

#ifndef CPMML_SRC_EXPRESSION_OUTPUTEXPRESSIONBUILDER_H_
#define CPMML_SRC_EXPRESSION_OUTPUTEXPRESSIONBUILDER_H_

#include <memory>

#include "associationoutput.h"
#include "confidence.h"
#include "entityid.h"
#include "expression/expression.h"
#include "expression/fieldref.h"
#include "outputexpressiontype.h"
#include "predictedValue.h"
#include "probability.h"
#include "reasoncode.h"
#include "residual.h"
#include "transformedvalue.h"

/**
 * @class OutputExpressionBuilder
 *
 * Factory class to create OutputExpression objects.
 */
class OutputExpressionBuilder {
 public:
  inline static std::shared_ptr<OutputExpression> build(const XmlNode& node, const unsigned int& output_index,
                                                        const DataType& output_type,
                                                        const std::shared_ptr<Indexer>& indexer,
                                                        const std::string& model_target,
                                                        const MiningFunction& mining_function) {
    switch (OutputExpressionType::read(node).value) {
      case OutputExpressionType::OutputExpressionTypeValue::PREDICTED_VALUE:
        return std::make_shared<PredictedValue>(
            model_target, indexer, output_index, output_type,
            indexer->contains(model_target) ? indexer->get_type(model_target) : DataType::DataTypeValue::STRING);
      case OutputExpressionType::OutputExpressionTypeValue::PREDICTED_DISPLAY_VALUE:
        return std::make_shared<PredictedDisplayValue>(model_target, indexer, output_index, output_type);
      case OutputExpressionType::OutputExpressionTypeValue::TRANSFORMED_VALUE:
        return std::make_shared<TransformedValue>(node, indexer, output_index, output_type);
      case OutputExpressionType::OutputExpressionTypeValue::PROBABILITY:
        return std::make_shared<Probability>(
            node, indexer, output_index, output_type,
            indexer->contains(model_target) ? indexer->get_type(model_target) : DataType::DataTypeValue::STRING);
      case OutputExpressionType::OutputExpressionTypeValue::ENTITY_ID:
        // Association models use entityId to reference rule IDs (with algorithm/rank attrs)
        if (node.exists_attribute("algorithm"))
          return std::make_shared<AssociationOutput>(node, indexer, output_index, output_type,
                                                      AssociationOutput::RuleFeature::RULE_ID);
        return std::make_shared<EntityId>(node, indexer, output_index, output_type);
      case OutputExpressionType::OutputExpressionTypeValue::RESIDUAL:
        return std::make_shared<Residual>(
            node, indexer, output_index, output_type, model_target,
            indexer->contains(model_target) ? indexer->get_type(model_target) : DataType::DataTypeValue::STRING,
            mining_function);
      case OutputExpressionType::OutputExpressionTypeValue::RULE_VALUE:
        return AssociationOutput::from_rule_value(node, indexer, output_index, output_type);
      case OutputExpressionType::OutputExpressionTypeValue::ANTECEDENT:
        return std::make_shared<AssociationOutput>(node, indexer, output_index, output_type,
                                                    AssociationOutput::RuleFeature::ANTECEDENT);
      case OutputExpressionType::OutputExpressionTypeValue::CONSEQUENT:
        return std::make_shared<AssociationOutput>(node, indexer, output_index, output_type,
                                                    AssociationOutput::RuleFeature::CONSEQUENT);
      case OutputExpressionType::OutputExpressionTypeValue::RULE:
        return std::make_shared<AssociationOutput>(node, indexer, output_index, output_type,
                                                    AssociationOutput::RuleFeature::RULE);
      case OutputExpressionType::OutputExpressionTypeValue::RULE_ID:
        return std::make_shared<AssociationOutput>(node, indexer, output_index, output_type,
                                                    AssociationOutput::RuleFeature::RULE_ID);
      case OutputExpressionType::OutputExpressionTypeValue::SUPPORT:
        return std::make_shared<AssociationOutput>(node, indexer, output_index, output_type,
                                                    AssociationOutput::RuleFeature::SUPPORT);
      case OutputExpressionType::OutputExpressionTypeValue::CONFIDENCE:
        // Same split as entityId above: with an algorithm attribute this names a
        // ranked association rule, without one it is the confidence of whatever
        // the model matched.
        if (node.exists_attribute("algorithm"))
          return std::make_shared<AssociationOutput>(node, indexer, output_index, output_type,
                                                      AssociationOutput::RuleFeature::CONFIDENCE);
        return std::make_shared<Confidence>(indexer, output_index, output_type);
      case OutputExpressionType::OutputExpressionTypeValue::LIFT:
        return std::make_shared<AssociationOutput>(node, indexer, output_index, output_type,
                                                    AssociationOutput::RuleFeature::LIFT);
      case OutputExpressionType::OutputExpressionTypeValue::REASON_CODE:
        return std::make_shared<ReasonCode>(node, indexer, output_index, output_type);
      default:
        return nullptr;
    }
  }
};

#endif  // CPMML_SRC_EXPRESSION_OUTPUTEXPRESSIONBUILDER_H_
