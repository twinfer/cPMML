/*******************************************************************************
 * The text content of an element (typed-core P6.20, B72).
 *
 * XML 1.0 (Fifth Edition) §3.1: "content ::= CharData? ((element | Reference
 * | CDSect | PI | Comment) CharData?)*". §2.5: comments "are not part of the
 * document's character data"; §2.6: "PIs are not part of the document's
 * character data"; §2.7: "Within a CDATA section, only the CDEnd string is
 * recognized as markup", its content is character data. So the text of
 * <Constant>1<!-- c -->2</Constant> is "12" and that of
 * <Array>a<![CDATA[ b]]></Array> is "a b". pugixml keeps one node per piece
 * (child_value() and text() answer the first one only, which is what every
 * reader did before P6.20) and, with the engine's flags, drops a piece that
 * is only blanks: "1<!-- c --> <!-- c -->2" is the pieces "1" and "2".
 *
 * text() joins the pieces the parsed document holds. Where a piece was
 * dropped, the joined text is not the element's: TextContent finds those
 * elements once per document (only a document that has a comment, a PI or a
 * CDATA section can have one) by parsing the text again keeping every blank
 * and the comments and PIs, and walking it beside the document read; text()
 * answers the full text for them while a TextContent is current (the binder
 * while it binds, LoadScope::Active while the engine builds the model).
 *
 * Blank-only content: the XML reader drops it (`<x>  </x>` has no text node;
 * D54), a Constant keeps it (P2.3, LoadScope::lone_blanks). The same holds
 * when comments split it: `<x><!-- c -->  </x>` reads as `<x>  </x>` does
 * (Blanks::Drop gives "", Blanks::Keep the blanks), unless a CDATA section is
 * part of it, which the reader never drops.
 *******************************************************************************/

#ifndef CPMML_XML_TEXT_H
#define CPMML_XML_TEXT_H

#include <cstring>
#include <pugixml.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cpmml::xml {

// XML 1.0 §2.3: "S ::= (#x20 | #x9 | #xD | #xA)+".
inline bool is_blank(std::string_view s) {
  for (const char c : s)
    if (c != ' ' && c != '\t' && c != '\r' && c != '\n') return false;
  return true;
}

inline bool is_text(pugi::xml_node n) { return n.type() == pugi::node_pcdata || n.type() == pugi::node_cdata; }

class TextContent {
 public:
  // `text` is the document `root` was parsed from (both outlive this).
  TextContent(std::string_view text, pugi::xml_node root) : text_(text), root_(root.root()) {}
  TextContent(const TextContent&) = delete;
  TextContent& operator=(const TextContent&) = delete;

  struct Full {
    std::string text;  // every piece of character data, in document order
    bool cdata;        // a CDATA section is one of them
  };

  // The full text of `element` when the parsed document does not hold all
  // of it in its text nodes (a piece next to a comment, a PI or a CDATA
  // section was dropped), else nullptr.
  const Full* find(pugi::xml_node element) const {
    if (!built_) build();
    if (full_.empty()) return nullptr;
    const auto it = full_.find(element.internal_object());
    return it == full_.end() ? nullptr : &it->second;
  }

  static const TextContent*& current() {
    thread_local const TextContent* c = nullptr;
    return c;
  }

  class Active {
   public:
    explicit Active(const TextContent& t) : previous_(current()) { current() = &t; }
    ~Active() { current() = previous_; }
    Active(const Active&) = delete;
    Active& operator=(const Active&) = delete;

   private:
    const TextContent* previous_;
  };

  // Whether `text` may hold a comment, a PI (other than the XML
  // declaration) or a CDATA section: "<!" or "<?" outside the declaration.
  // A document that is not in an ASCII-compatible encoding (a NUL in its
  // first four bytes, or a UTF-16 byte order mark) is scanned after
  // pugixml's conversion, so it is answered yes.
  static bool may_split(std::string_view text) {
    if (text.size() >= 2 &&
        ((static_cast<unsigned char>(text[0]) == 0xFE && static_cast<unsigned char>(text[1]) == 0xFF) ||
         (static_cast<unsigned char>(text[0]) == 0xFF && static_cast<unsigned char>(text[1]) == 0xFE)))
      return true;
    for (std::size_t i = 0; i < text.size() && i < 4; i++)
      if (text[i] == '\0') return true;
    const char* begin = text.data();
    const char* end = begin + text.size();
    for (const char* p = begin; (p = static_cast<const char*>(std::memchr(p, '!', end - p))); p++)
      if (p > begin && p[-1] == '<') return true;
    for (const char* p = begin; (p = static_cast<const char*>(std::memchr(p, '?', end - p))); p++) {
      if (p == begin || p[-1] != '<') continue;
      // "<?xml" then S: the declaration (XML 1.0 §2.8; a PI target "xml"
      // in any case is reserved, §2.6), not a PI.
      if (end - p >= 5 && std::memcmp(p + 1, "xml", 3) == 0 &&
          (p[4] == ' ' || p[4] == '\t' || p[4] == '\r' || p[4] == '\n'))
        continue;
      return true;
    }
    return false;
  }

 private:
  void build() const {
    built_ = true;
    if (!root_ || !may_split(text_)) return;
    pugi::xml_document full;
    const unsigned flags = pugi::parse_default | pugi::parse_ws_pcdata | pugi::parse_comments | pugi::parse_pi;
    if (!full.load_buffer(text_.data(), text_.size(), flags))
      throw std::logic_error("TextContent: the document does not parse again");
    // The two parses hold the same elements in the same order (they differ
    // in text, comment and PI nodes only): walk them side by side.
    std::vector<std::pair<pugi::xml_node, pugi::xml_node>> stack{{root_, full}};
    while (!stack.empty()) {
      const auto [read, all] = stack.back();
      stack.pop_back();
      pugi::xml_node r = read.first_child();
      bool elements = false, split = false, cdata = false;
      for (pugi::xml_node c = all.first_child(); c; c = c.next_sibling()) {
        switch (c.type()) {
          case pugi::node_element:
            elements = true;
            while (r && r.type() != pugi::node_element) r = r.next_sibling();
            if (!r || std::strcmp(r.name(), c.name()) != 0)
              throw std::logic_error(std::string("TextContent: element ") + c.name() + " not found in the document");
            stack.emplace_back(r, c);
            r = r.next_sibling();
            break;
          case pugi::node_comment:
          case pugi::node_pi:
            split = true;
            break;
          case pugi::node_cdata:
            split = cdata = true;
            break;
          default:
            break;
        }
      }
      // Only an element without element children has text a reader reads.
      if (elements || !split || read.type() != pugi::node_element) continue;
      Full f{std::string(), cdata};
      for (pugi::xml_node c = all.first_child(); c; c = c.next_sibling())
        if (is_text(c)) f.text += c.value();
      full_.emplace(read.internal_object(), std::move(f));
    }
  }

  std::string_view text_;
  pugi::xml_node root_;
  mutable bool built_ = false;
  mutable std::unordered_map<const void*, Full> full_;
};

enum class Blanks : bool { Drop, Keep };

// The element's text content: every PCDATA and CDATA child, comments and PIs
// left out (see the file comment, and Blanks there).
inline std::string text(pugi::xml_node element, Blanks blanks = Blanks::Drop) {
  if (const TextContent* t = TextContent::current())
    if (const TextContent::Full* f = t->find(element))
      return blanks == Blanks::Drop && !f->cdata && is_blank(f->text) ? std::string() : f->text;
  const pugi::xml_node first = element.first_child();
  if (!first) return {};
  if (!first.next_sibling()) return is_text(first) ? std::string(first.value()) : std::string();
  std::string out;
  for (pugi::xml_node c = first; c; c = c.next_sibling())
    if (is_text(c)) out += c.value();
  return out;
}

}  // namespace cpmml::xml

#endif
