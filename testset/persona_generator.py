from ragas.testset.persona import Persona

persona_beginner_developer = Persona(
    name="Beginner AI Developer",
    role_description="Is new to AI Engineering and has limited knowledge of concepts such as LLMs, embeddings, RAG, and vector databases. Needs simple explanations, definitions, examples, and step-by-step guidance to understand concepts presented in scientific articles.",
)

persona_experienced_developer = Persona(
    name="Experienced AI Developer",
    role_description="Has experience in software development and basic knowledge of AI and machine learning. Wants to efficiently explore scientific articles, understand technical approaches, compare methods, and discover practical ways to implement AI Engineering concepts in real-world applications.",
)

persona_research_oriented_developer = Persona(
    name="Research-Oriented AI Developer",
    role_description="Has a strong interest in AI Engineering research and expects technically accurate, detailed answers. Focuses on understanding methodologies, model architectures, experiments, limitations, findings, and relationships between different scientific articles. Prefers evidence-based answers grounded in the provided research literature.",
)

personas = [
    persona_beginner_developer,
    persona_experienced_developer,
    persona_research_oriented_developer,
]