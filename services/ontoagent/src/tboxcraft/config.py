# Every entity, property, edge, document, paragraph and CQ IRI is this prefix and an id only.
DEFAULT_BASE_IRI = "http://ontoops.local/default/"
# The vocabulary of this service's own classes and relations, apart from any document's base IRI.
ONTOOPS_NAMESPACE = "http://ontoops.local/ns/"
RELATION_ASSERTS = "asserts"
RELATION_SUBCLASS_OF = "subclass_of"
PROPERTY_OBJECT = "object"
PROPERTY_DATATYPE = "datatype"
# The OOPS! service scans a whole ontology per request; the legacy client waited this long.
OOPS_TIMEOUT_SECONDS = 120
# A draft has no axioms, so HermiT's time is JVM start and loading; the OOPS! bound covers both.
HERMIT_TIMEOUT_SECONDS = 120
