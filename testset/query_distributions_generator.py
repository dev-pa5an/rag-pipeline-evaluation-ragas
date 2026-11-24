from ragas.testset.synthesizers.single_hop.specific import SingleHopSpecificQuerySynthesizer
from ragas.testset.synthesizers.multi_hop.specific import MultiHopSpecificQuerySynthesizer
from ragas.testset.synthesizers.multi_hop.abstract import MultiHopAbstractQuerySynthesizer
from clients import llm

# kg.relationships.types = {'keyphrases_overlap', 'next', 'summary_similarity', 'child'}

query_distribution_singlehop_specific = [
    # (
    #     SingleHopSpecificQuerySynthesizer(llm=llm, property_name="headlines"),
    #     0.5
    # ),
    (
        SingleHopSpecificQuerySynthesizer(llm=llm, property_name="keyphrases"),
        1
    )  
]

query_distribution_multihop_specific = [
    (
        MultiHopSpecificQuerySynthesizer(llm=llm, property_name="keyphrases", relation_type="keyphrases_overlap"),
        1
    )
]
query_distribution_multihop_abstract = [
    (
        MultiHopAbstractQuerySynthesizer(llm=llm, relation_property="summary_similarity", abstract_property_name="keyphrases"),
        1
    )
]

