from doc_to_atom.runtime.squad_annotation import safe_squad_xml_text


def test_xml_repair_escapes_only_bare_ampersand_in_text():
    original = "<atom>R&B &amp; Jazz &#38; Rock</atom>"
    repaired = "<atom>R&amp;B &amp; Jazz &#38; Rock</atom>"
    assert safe_squad_xml_text(original) == repaired
    assert safe_squad_xml_text(repaired) == repaired


def test_xml_repair_preserves_malformed_markup_for_validation():
    invalid_xml = ('<atom label="R&B">R&B</atom>', '<atom>R&B</quote>')
    for source in invalid_xml:
        assert safe_squad_xml_text(source) == source
