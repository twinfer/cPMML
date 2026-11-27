/*******************************************************************************
 * PMML elements by namespace, not by prefix (typed-core P6.49).
 *
 * Namespaces in XML 1.0 (Third Edition) §1: an element's name is an
 * "expanded name", "a pair consisting of a namespace name and a local name";
 * §6.2: "A default namespace declaration applies to all unprefixed element
 * names within its scope"; §5 "Namespace constraint: Prefix Declared: The
 * namespace prefix, unless it is xml or xmlns, MUST have been declared". So
 * <p:Node xmlns:p="http://www.dmg.org/PMML-4_4"> is the PMML element Node,
 * whatever the prefix. pmml-4-4.xsd declares every element in its
 * targetNamespace; GeneralStructure.html: "PMML cannot be mixed with content
 * of a different namespace", except inside Extension (pmml-4-4.xsd
 * `<xs:any processContents="skip" .../>`).
 *
 * Every reader of cPMML (pugixml child(name), name() comparisons, XmlNode,
 * the binder's walks, kElementRules, LoadScope, TextContent) compares an
 * element's qualified name as written. normalize_namespaces rewrites the
 * document text once, at load, before any reader runs (ModelBuilder::build,
 * Binder(std::string_view)), so that every reader sees the same normalized
 * document and its text views (LoadScope, TextContent, referenced_names)
 * stay those of the parsed text:
 *   - the PMML namespaces are no namespace (documents without one load, as
 *     before), the namespace of the root PMML element, and every
 *     http://www.dmg.org/PMML-<d>_<d> and https://www.dmg.org/PMML-<d>_<d>
 *     (the PMML 3.0 to 4.4 schemas' targetNamespace; the 4.4.1 schema as
 *     published writes https);
 *   - a prefixed element in a PMML namespace loses its prefix, in its start
 *     and end tag (<p:Node> -> <Node>);
 *   - a prefixed element in another namespace, or whose prefix is not
 *     declared, outside an Extension, is not a PMML element: it is removed
 *     with everything in it (W-ELEMENT-FOREIGN), so that no reader counts it
 *     among an element's children; its bytes are replaced by a comment
 *     holding its line ends only, so line numbers stay those of the
 *     document. Its parent also loses its blank-only character data pieces
 *     (likewise replaced by their line ends), which the XML reader dropped
 *     while the foreign element was a child (an element child makes no
 *     blank piece a lone one), so the parent's text is the one read before
 *     P6.49: `<Constant> <x:a/> </Constant>` stays "", not "  " (D98).
 *     Inside an Extension or an InlineTable row, the two elements whose
 *     content pmml-4-4.xsd leaves open (`<xs:any
 *     processContents="skip"/>`), it is kept as written (a row's column
 *     element is looked up by the name its column attribute gives, e.g.
 *     JPMML's <data:input xmlns:data="http://jpmml.org/jpmml-model/InlineTable">);
 *   - an unprefixed element is read as a PMML element whatever its default
 *     namespace (documents that load keep loading); an element that makes a
 *     namespace other than PMML's the default one outside an Extension, and
 *     a PMML root in no namespace or in another one, get
 *     W-NAMESPACE-NOT-PMML;
 *   - attributes are left as written: PMML's attributes are unprefixed (no
 *     namespace, §6.2: "The namespace name for an unprefixed attribute name
 *     always has no value"), so a prefixed attribute is never one of them,
 *     and no reader looks one up by a prefixed name.
 * Nothing else changes: the bytes outside the rewritten tags are copied.
 *
 * Cost: a document whose namespace declarations are all on its root, which
 * binds no prefix to a PMML namespace and whose root is unprefixed, has
 * nothing to rewrite; that is found by one memchr pass over its colons (a
 * prefixed name, a prefix declaration and a namespace URI all hold one),
 * and only a document that has one in such a place is scanned tag by tag.
 * A document not in an ASCII-compatible encoding (UTF-16, UTF-32) is not
 * scanned: a prefixed root is a load error there, any other element is read
 * as written.
 *******************************************************************************/

#ifndef CPMML_XML_NAMESPACE_H
#define CPMML_XML_NAMESPACE_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cpmml::xml {

struct NamespaceNote {
  enum class Kind : unsigned char {
    Foreign,  // W-ELEMENT-FOREIGN: an element of another namespace, removed
    NotPmml,  // W-NAMESPACE-NOT-PMML: unprefixed elements of another namespace, read as PMML
  };
  Kind kind;
  std::uint32_t line;  // 1-based, of the document (the same in the normalized text)
  std::string message;
};

struct Namespaces {
  bool changed = false;    // `text` holds the normalized document
  std::vector<char> text;  // the input's bytes with the rewritten tags, when changed
  std::vector<NamespaceNote> notes;
  std::string error;  // a load error: the document cannot be read as PMML
};

namespace ns_detail {

inline constexpr std::string_view kXmlNamespace = "http://www.w3.org/XML/1998/namespace";

inline bool is_space(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

// http(s)://www.dmg.org/PMML-<digit>_<digit>
inline bool dmg_namespace(std::string_view uri) {
  constexpr std::string_view http = "http://www.dmg.org/PMML-", https = "https://www.dmg.org/PMML-";
  std::string_view rest;
  if (uri.substr(0, http.size()) == http)
    rest = uri.substr(http.size());
  else if (uri.substr(0, https.size()) == https)
    rest = uri.substr(https.size());
  else
    return false;
  return rest.size() == 3 && rest[0] >= '0' && rest[0] <= '9' && rest[1] == '_' && rest[2] >= '0' && rest[2] <= '9';
}

// XML 1.0 §3.3.3 (attribute-value normalization of a CDATA attribute) and
// §4.6 (the predefined entities) over an attribute's raw value; a reference
// to an entity the document declares is kept as written, as pugixml keeps it
// (no reader of cPMML expands one): a namespace URI written with one is read
// as that text, a foreign namespace, and the W-ELEMENT-FOREIGN note says so.
inline std::string attribute_value(std::string_view raw) {
  std::string out;
  for (std::size_t i = 0; i < raw.size(); i++) {
    const char c = raw[i];
    if (c == '\t' || c == '\n' || c == '\r') {
      out += ' ';
      continue;
    }
    if (c != '&') {
      out += c;
      continue;
    }
    const std::size_t semi = raw.find(';', i);
    if (semi == std::string_view::npos) {
      out += c;
      continue;
    }
    const std::string_view ref = raw.substr(i + 1, semi - i - 1);
    unsigned long code = 0;
    bool known = true;
    if (ref == "lt")
      code = '<';
    else if (ref == "gt")
      code = '>';
    else if (ref == "amp")
      code = '&';
    else if (ref == "quot")
      code = '"';
    else if (ref == "apos")
      code = '\'';
    else if (ref.size() > 1 && ref[0] == '#') {
      const bool hex = ref[1] == 'x';
      for (std::size_t k = hex ? 2 : 1; k < ref.size() && known; k++) {
        const char d = ref[k];
        int v = -1;
        if (d >= '0' && d <= '9')
          v = d - '0';
        else if (hex && d >= 'a' && d <= 'f')
          v = d - 'a' + 10;
        else if (hex && d >= 'A' && d <= 'F')
          v = d - 'A' + 10;
        if (v < 0 || code > 0x10FFFF)
          known = false;
        else
          code = code * (hex ? 16 : 10) + static_cast<unsigned long>(v);
      }
      if (ref.size() == (hex ? 2u : 1u)) known = false;
    } else {
      known = false;
    }
    if (!known || code > 0x10FFFF) {
      out += c;
      continue;
    }
    // UTF-8 of the code point
    if (code < 0x80) {
      out += static_cast<char>(code);
    } else if (code < 0x800) {
      out += static_cast<char>(0xC0 | (code >> 6));
      out += static_cast<char>(0x80 | (code & 0x3F));
    } else if (code < 0x10000) {
      out += static_cast<char>(0xE0 | (code >> 12));
      out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (code & 0x3F));
    } else {
      out += static_cast<char>(0xF0 | (code >> 18));
      out += static_cast<char>(0x80 | ((code >> 12) & 0x3F));
      out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (code & 0x3F));
    }
    i = semi;
  }
  return out;
}

// Whether the bytes are in an encoding where markup is ASCII (UTF-8, with or
// without its byte order mark, ISO-8859-1, ...): not UTF-16 or UTF-32, which
// have a byte order mark or a NUL in their first four bytes (XML 1.0
// Appendix F.1).
inline bool ascii_compatible(std::string_view t) {
  if (t.size() >= 2 && ((static_cast<unsigned char>(t[0]) == 0xFE && static_cast<unsigned char>(t[1]) == 0xFF) ||
                        (static_cast<unsigned char>(t[0]) == 0xFF && static_cast<unsigned char>(t[1]) == 0xFE)))
    return false;
  for (std::size_t i = 0; i < t.size() && i < 4; i++)
    if (t[i] == '\0') return false;
  return true;
}

class Normalizer {
 public:
  explicit Normalizer(std::string_view t) : t_(t) {}

  Namespaces run() {
    Namespaces out;
    std::size_t i = 0;
    // The prolog: the XML declaration, comments, PIs, the document type
    // declaration, then the root's start tag.
    for (;;) {
      const std::size_t lt = t_.find('<', i);
      if (lt == std::string_view::npos || lt + 1 >= t_.size()) return out;  // no root: the parser said so
      if (t_[lt + 1] == '?' || t_[lt + 1] == '!') {
        i = skip_markup(lt);
        continue;
      }
      i = lt;
      break;
    }
    Tag root;
    start_tag(i, root);
    const std::size_t root_colon = root.name.find(':');
    const std::string_view root_prefix =
        root_colon == std::string_view::npos ? std::string_view() : root.name.substr(0, root_colon);
    const std::string_view root_local =
        root_colon == std::string_view::npos ? root.name : root.name.substr(root_colon + 1);
    if (root_local != "PMML") return out;  // not a PMML document: ModelBuilder and the binder say so
    for (const Attr& a : root.attrs) declare(a);
    const std::string* root_uri = lookup(root_prefix);
    if (!root_prefix.empty() && (root_uri == nullptr || root_uri->empty())) {
      out.error = "not a PMML document: the root element is <" + std::string(root.name) +
                  ">, whose namespace prefix \"" + std::string(root_prefix) + "\" is not declared";
      return out;
    }
    root_ns_ = root_uri ? *root_uri : std::string();
    if (root_ns_.empty())
      out.notes.push_back({NamespaceNote::Kind::NotPmml, line_of(root.begin),
                           "the PMML element is in no namespace (PMML 4.4's is http://www.dmg.org/PMML-4_4): its "
                           "elements are read as PMML elements"});
    else if (!dmg_namespace(root_ns_))
      out.notes.push_back({NamespaceNote::Kind::NotPmml, line_of(root.begin),
                           "the PMML element is in the namespace \"" + root_ns_ +
                               "\", not a PMML namespace (http://www.dmg.org/PMML-4_4): its elements are read as "
                               "PMML elements"});
    bool scan = !root_prefix.empty();
    for (std::size_t b = 1; b < bindings_.size() && !scan; b++)
      if (!bindings_[b].first.empty() && is_pmml(bindings_[b].second)) scan = true;
    if (!scan && !colon_after(root.end)) return out;
    bindings_.resize(1);
    scan_from(root.begin, out);
    return out;
  }

 private:
  struct Attr {
    std::string_view name;
    std::string_view raw;
  };
  struct Tag {
    std::size_t begin = 0, end = 0;  // '<' .. past '>'
    std::string_view name;
    std::size_t name_at = 0;
    bool empty = false;
    std::vector<Attr> attrs;
  };
  struct Frame {
    std::string_view name;
    std::size_t bindings;    // bindings_ size before this element's declarations
    std::size_t strip;       // prefix bytes to remove from the end tag's name (with the colon)
    bool extension;          // inside a PMML Extension or row (this element or an ancestor)
    bool dropped;            // this element or an ancestor is removed
    std::size_t drop_begin;  // this element is the removed one: its '<'
    bool drop_here;
    bool lost_foreign = false;  // a child of this element was removed
    // The blank-only character data pieces directly in this element (the
    // bytes between two pieces of markup), [begin, end).
    std::vector<std::pair<std::size_t, std::size_t>> blank_pieces;
  };
  struct Edit {
    std::size_t at, length;
    std::string with;
  };

  std::string_view t_;
  std::string root_ns_;
  // prefix ("" for the default namespace) -> URI ("" undeclares), innermost last
  std::vector<std::pair<std::string_view, std::string>> bindings_{{"xml", std::string(kXmlNamespace)}};
  std::size_t lines_at_ = 0;
  std::uint32_t lines_ = 1;

  [[noreturn]] static void malformed(const char* what) {
    throw std::logic_error(std::string("normalize_namespaces: the parsed document has ") + what);
  }

  char at(std::size_t i) const {
    if (i >= t_.size()) malformed("an unterminated tag");
    return t_[i];
  }

  // Line of byte `offset`, for offsets in increasing order.
  std::uint32_t line_of(std::size_t offset) {
    for (; lines_at_ < offset && lines_at_ < t_.size(); lines_at_++)
      if (t_[lines_at_] == '\n') lines_++;
    return lines_;
  }

  bool is_pmml(const std::string& uri) const { return uri.empty() || uri == root_ns_ || dmg_namespace(uri); }

  const std::string* lookup(std::string_view prefix) const {
    for (auto it = bindings_.rbegin(); it != bindings_.rend(); ++it)
      if (it->first == prefix) return &it->second;
    return nullptr;
  }

  // An xmlns or xmlns:p attribute: its binding.
  bool declare(const Attr& a) {
    if (a.name == "xmlns") {
      bindings_.emplace_back(std::string_view(), attribute_value(a.raw));
      return true;
    }
    if (a.name.size() > 6 && a.name.substr(0, 6) == "xmlns:") {
      bindings_.emplace_back(a.name.substr(6), attribute_value(a.raw));
      return true;
    }
    return false;
  }

  static bool name_stop(char c) { return is_space(c) || c == '/' || c == '>' || c == '='; }

  // A comment, PI, CDATA section or document type declaration at `i`: the
  // offset past it.
  std::size_t skip_markup(std::size_t i) const {
    const auto past = [&](std::string_view end, std::size_t from) {
      const std::size_t e = t_.find(end, from);
      if (e == std::string_view::npos) malformed("an unterminated comment, PI or CDATA section");
      return e + end.size();
    };
    if (at(i + 1) == '?') return past("?>", i + 2);
    if (t_.substr(i, 4) == "<!--") return past("-->", i + 4);
    if (t_.substr(i, 9) == "<![CDATA[") return past("]]>", i + 9);
    // <!DOCTYPE ... [ internal subset ] >: quotes, brackets and comments
    std::size_t k = i + 2;
    int brackets = 0;
    char quote = 0;
    for (;; k++) {
      const char c = at(k);
      if (quote) {
        if (c == quote) quote = 0;
      } else if (c == '"' || c == '\'') {
        quote = c;
      } else if (c == '[') {
        brackets++;
      } else if (c == ']') {
        brackets--;
      } else if (c == '<' && t_.substr(k, 4) == "<!--") {
        k = past("-->", k + 4) - 1;
      } else if (c == '<' && t_.substr(k, 2) == "<?") {
        k = past("?>", k + 2) - 1;
      } else if (c == '>' && brackets <= 0) {
        return k + 1;
      }
    }
  }

  void start_tag(std::size_t i, Tag& tag) const {
    tag = Tag();
    tag.begin = i;
    std::size_t k = i + 1;
    while (!name_stop(at(k))) k++;
    tag.name_at = i + 1;
    tag.name = t_.substr(i + 1, k - i - 1);
    if (tag.name.empty()) malformed("an element without a name");
    for (;;) {
      while (is_space(at(k))) k++;
      if (at(k) == '>') {
        tag.end = k + 1;
        return;
      }
      if (at(k) == '/' && at(k + 1) == '>') {
        tag.end = k + 2;
        tag.empty = true;
        return;
      }
      const std::size_t a = k;
      while (!name_stop(at(k))) k++;
      const std::string_view name = t_.substr(a, k - a);
      while (is_space(at(k))) k++;
      if (at(k) != '=' || name.empty()) malformed("an attribute without a value");
      k++;
      while (is_space(at(k))) k++;
      const char quote = at(k);
      if (quote != '"' && quote != '\'') malformed("an unquoted attribute value");
      const std::size_t v = t_.find(quote, k + 1);
      if (v == std::string_view::npos) malformed("an unterminated attribute value");
      tag.attrs.push_back(Attr{name, t_.substr(k + 1, v - k - 1)});
      k = v + 1;
    }
  }

  // Whether a colon after `from` may be part of a prefixed element name, of a
  // namespace declaration's attribute name (xmlns:p) or of its value (a
  // namespace URI has a scheme, "http:", "urn:"). A colon in character data
  // or in another attribute's value is neither (a "11:32:21" timestamp, a
  // URL in a Header); one inside a comment may be taken for one, and the
  // tag-by-tag scan then finds nothing to do.
  bool colon_after(std::size_t from) const {
    const char* const base = t_.data();
    const char* const end = base + t_.size();
    const auto stop = [](char c) { return is_space(c) || c == '<' || c == '>' || c == '"' || c == '\'' || c == '='; };
    // Every colon of one token (the bytes between two stop characters) has
    // the same answer: each token is looked at once, from its first colon,
    // and the search goes on past its end (linear in the text).
    std::size_t token_end = from;
    for (const char* p = base + from; (p = static_cast<const char*>(std::memchr(p, ':', end - p)));
         p = base + token_end) {
      const std::size_t c = static_cast<std::size_t>(p - base);
      std::size_t j = c;
      while (j > from && !stop(t_[j - 1])) j--;
      if (j > from && t_[j - 1] == '<') return true;  // <p:Name, </p:Name (token "/p"), <!--x:
      std::size_t k = c + 1;
      while (k < t_.size() && !stop(t_[k])) k++;
      token_end = k;
      while (k < t_.size() && is_space(t_[k])) k++;
      if (k < t_.size() && t_[k] == '=') {
        if (t_.substr(j, 6) == "xmlns:") return true;
        continue;  // another prefixed attribute (xsi:schemaLocation)
      }
      if (j > from && (t_[j - 1] == '"' || t_[j - 1] == '\'')) {
        std::size_t q = j - 1;
        while (q > from && is_space(t_[q - 1])) q--;
        if (q > from && t_[q - 1] == '=') {
          q--;
          while (q > from && is_space(t_[q - 1])) q--;
          if (q >= from + 6 && t_.substr(q - 5, 5) == "xmlns" && is_space(t_[q - 6])) return true;
        }
      }
    }
    return false;
  }

  static std::string line_ends(std::string_view removed) {
    std::size_t n = 0;
    for (const char c : removed)
      if (c == '\n') n++;
    return n == 0 ? std::string() : "<!--" + std::string(n, '\n') + "-->";
  }

  // An element that loses a foreign child also loses its blank-only
  // character data pieces. Before P6.49 the foreign child was an element
  // child, so the XML reader (pugixml without parse_ws_pcdata, the engine's
  // flags and LoadScope::lone_blanks' parse_ws_pcdata_single alike) dropped
  // every blank-only piece of the element: `<Constant> <x:a/> </Constant>`
  // read "" and `<Constant> <x:a/>b</Constant>` read "b". Removing the child
  // alone would join those pieces into one (" " and " " into "  ", a lone
  // blank text a Constant keeps; " " and "b" into " b"); removing them as
  // well keeps the text every reader saw. Line ends are kept in a comment.
  void drop_blank_pieces(const Frame& f, std::vector<Edit>& edits) const {
    for (const auto& [b, e] : f.blank_pieces) edits.push_back(Edit{b, e - b, line_ends(t_.substr(b, e - b))});
  }

  void scan_from(std::size_t i, Namespaces& out) {
    std::vector<Frame> stack;
    std::vector<Edit> edits;
    for (;;) {
      const std::size_t lt = t_.find('<', i);
      if (lt == std::string_view::npos) malformed("an unclosed element");
      // The character data piece between the previous markup and this one,
      // directly in the innermost open element.
      if (lt > i && !stack.empty() && !stack.back().dropped) {
        bool blank = true;
        for (std::size_t k = i; k < lt && blank; k++) blank = is_space(t_[k]);
        if (blank) stack.back().blank_pieces.emplace_back(i, lt);
      }
      i = lt;
      const char next = at(i + 1);
      if (next == '?' || next == '!') {
        i = skip_markup(i);
        continue;
      }
      if (next == '/') {
        std::size_t k = i + 2;
        while (!name_stop(at(k))) k++;
        const std::string_view name = t_.substr(i + 2, k - i - 2);
        while (is_space(at(k))) k++;
        if (at(k) != '>') malformed("a malformed end tag");
        if (stack.empty() || stack.back().name != name) malformed("an end tag that closes no element");
        const Frame f = std::move(stack.back());
        stack.pop_back();
        bindings_.resize(f.bindings);
        if (f.strip) edits.push_back(Edit{i + 2, f.strip, std::string()});
        if (f.drop_here) {
          edits.push_back(
              Edit{f.drop_begin, k + 1 - f.drop_begin, line_ends(t_.substr(f.drop_begin, k + 1 - f.drop_begin))});
          if (!stack.empty()) stack.back().lost_foreign = true;
        }
        if (f.lost_foreign) drop_blank_pieces(f, edits);
        i = k + 1;
        if (stack.empty()) break;
        continue;
      }
      Tag tag;
      start_tag(i, tag);
      Frame f{tag.name, bindings_.size(), 0, false, false, 0, false};
      const Frame* parent = stack.empty() ? nullptr : &stack.back();
      if (parent && parent->dropped) {
        f.dropped = true;
      } else {
        bool declares_default = false;
        for (const Attr& a : tag.attrs)
          if (declare(a) && a.name == "xmlns") declares_default = true;
        const bool in_extension = parent && parent->extension;
        const std::size_t colon = tag.name.find(':');
        if (colon != std::string_view::npos) {
          const std::string_view prefix = tag.name.substr(0, colon);
          const std::string_view local = tag.name.substr(colon + 1);
          const std::string* uri = lookup(prefix);
          const bool declared = uri != nullptr && !uri->empty() && prefix != "xmlns";
          if (declared && is_pmml(*uri)) {
            f.strip = colon + 1;
            edits.push_back(Edit{tag.name_at, colon + 1, std::string()});
            f.extension = in_extension || local == "Extension" || local == "row";
          } else if (!in_extension && parent) {
            f.dropped = f.drop_here = true;
            f.drop_begin = tag.begin;
            out.notes.push_back(
                {NamespaceNote::Kind::Foreign, line_of(tag.begin),
                 "<" + std::string(tag.name) + "> is not a PMML element (" +
                     (declared ? "its namespace is \"" + *uri + "\"" +
                                     (uri->find('&') != std::string::npos
                                          ? ", read as written: an entity reference other than XML's five is not "
                                            "expanded"
                                          : "")
                               : "its namespace prefix \"" + std::string(prefix) + "\" is not declared") +
                     "): it is ignored, with everything in it"});
          } else {
            f.extension = in_extension;
          }
        } else {
          f.extension = in_extension || tag.name == "Extension" || tag.name == "row";
          const std::string* uri = lookup(std::string_view());
          if (declares_default && parent && !in_extension && uri && !is_pmml(*uri))
            out.notes.push_back({NamespaceNote::Kind::NotPmml, line_of(tag.begin),
                                 "<" + std::string(tag.name) + "> makes \"" + *uri +
                                     "\" the default namespace, not a PMML namespace: its unprefixed elements are "
                                     "read as PMML elements"});
        }
      }
      if (tag.empty) {
        bindings_.resize(f.bindings);
        if (f.drop_here) {
          edits.push_back(Edit{tag.begin, tag.end - tag.begin, line_ends(t_.substr(tag.begin, tag.end - tag.begin))});
          if (!stack.empty()) stack.back().lost_foreign = true;
        }
        i = tag.end;
        if (stack.empty()) break;  // an empty root
        continue;
      }
      stack.push_back(std::move(f));
      i = tag.end;
    }
    if (edits.empty()) return;
    std::stable_sort(edits.begin(), edits.end(), [](const Edit& a, const Edit& b) { return a.at < b.at; });
    out.changed = true;
    out.text.reserve(t_.size());
    std::size_t from = 0;
    for (const Edit& e : edits) {
      if (e.at < from) malformed("overlapping rewrites");
      out.text.insert(out.text.end(), t_.begin() + static_cast<std::ptrdiff_t>(from),
                      t_.begin() + static_cast<std::ptrdiff_t>(e.at));
      out.text.insert(out.text.end(), e.with.begin(), e.with.end());
      from = e.at + e.length;
    }
    out.text.insert(out.text.end(), t_.begin() + static_cast<std::ptrdiff_t>(from), t_.end());
  }
};

}  // namespace ns_detail

// `text`: the document's bytes, already parsed (well-formed); `root_name`:
// the name of its document element as the parser read it (for a document
// that is not scanned, see the file comment).
inline Namespaces normalize_namespaces(std::string_view text, std::string_view root_name) {
  if (!ns_detail::ascii_compatible(text)) {
    Namespaces out;
    const std::size_t colon = root_name.find(':');
    if (colon != std::string_view::npos && root_name.substr(colon + 1) == "PMML")
      out.error = "not a PMML document: the root element is <" + std::string(root_name) +
                  ">; a namespace prefix is read only in a document in UTF-8 or another ASCII-compatible encoding";
    return out;
  }
  return ns_detail::Normalizer(text).run();
}

}  // namespace cpmml::xml

#endif
