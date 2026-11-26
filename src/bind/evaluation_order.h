/*******************************************************************************
 * Design item P6.22, decision (10m): which DerivedFields a model element
 * evaluates, the one rule the engine's DAG (core/dagbuilder.h) and the
 * binder's TransformationDictionary ordering check
 * (Binder::flush_td_categorical_orderings) share.
 *
 * A model element evaluates a DerivedField of its dictionary (the
 * TransformationDictionary, the LocalTransformations of the MiningModels it
 * is a segment of and its own, a later one shadowing an earlier one of the
 * same name) when every input of the DerivedField's expression is either a
 * DerivedField of that dictionary which the model element evaluates or a
 * field its MiningSchema lists; otherwise it drops it (B14, open, P7b.3:
 * FieldScope.html, TransformationDictionary DerivedFields "instantiated
 * inside a model element ... can only reference: MiningFields from the
 * MiningSchema of that model element"). The evaluated ones are returned in
 * dependency order (every DerivedField after the DerivedFields it reads).
 *
 * Before P6.22 the DAG builder recursed into a DerivedField input, and when
 * that input was dropped during the recursion it went on with the next
 * input and kept the field that read it, evaluated over the dropped input's
 * empty slot; dropped only when the input had been visited before. So whether
 * a field was kept depended on the iteration order of the dictionary (an
 * unordered_map's, B95): `d = FieldRef(f, mapMissingTo 7)` over a dropped
 * `f` was 7 or missing as the names hashed. Now a field over a dropped input
 * is dropped, whatever the order.
 *******************************************************************************/

#ifndef CPMML_BIND_EVALUATION_ORDER_H
#define CPMML_BIND_EVALUATION_ORDER_H

#include <string>
#include <unordered_set>
#include <vector>

namespace cpmml::bind {

// `names`: the dictionary's DerivedField names, in the order to visit them;
// `inputs_of(name)`: a range of the input names of that DerivedField's
// expression; `is_derived(name)`: whether the dictionary has a DerivedField
// of that name; `referenced(name)`: whether the model element's
// MiningSchema lists the field; `on_cycle(name)`: called when a DerivedField
// reaches itself through its inputs (the engine throws; a caller that returns
// takes the field as dropped).
template <class Names, class InputsOf, class IsDerived, class Referenced, class OnCycle>
std::vector<std::string> evaluation_order(const Names& names, InputsOf&& inputs_of, IsDerived&& is_derived,
                                          Referenced&& referenced, OnCycle&& on_cycle) {
  std::unordered_set<std::string> visited;  // decided: in `order` (evaluated) or in `removed`
  std::unordered_set<std::string> removed;
  std::unordered_set<std::string> in_progress;
  std::vector<std::string> order;
  // Whether the DerivedField `name` is evaluated.
  const auto visit = [&](const auto& self, const std::string& name) -> bool {
    if (visited.count(name)) return !removed.count(name);
    if (!in_progress.insert(name).second) {
      on_cycle(name);
      return false;
    }
    bool evaluated = true;
    for (const auto& input : inputs_of(name)) {
      const std::string& in = input;
      if (is_derived(in) ? !self(self, in) : !referenced(in)) {
        evaluated = false;
        break;
      }
    }
    in_progress.erase(name);
    visited.insert(name);
    if (evaluated)
      order.push_back(name);
    else
      removed.insert(name);
    return evaluated;
  };
  for (const auto& name : names) visit(visit, name);
  return order;
}

}  // namespace cpmml::bind

#endif
