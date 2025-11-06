import os
import json
import time
from pathlib import Path
from itertools import permutations
import PyPDF2
from google import genai
from dotenv import load_dotenv

load_dotenv()

# The client will automatically use the GOOGLE_API_KEY environment variable.
# Make sure to set this in your .env file.
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    print("Error: GOOGLE_API_KEY environment variable not set.")
    # You might want to exit or handle this case appropriately
    client = None
else:
    # The client will automatically pick up the GOOGLE_API_KEY environment variable.
    client = genai.Client()

# --- LLM Interaction Function ---

def query_llm(prompt: str, model_name: str = "gemini-2.5-pro") -> str:
    """
    Sends a prompt to the specified Google generative AI model and returns the response.
    Includes basic error handling and retries.
    """
    if not client:
        print("Google AI Client not initialized. Cannot query LLM.")
        return None
    try:
        # The new method uses client.models.generate_content
        response = client.models.generate_content(
            model=f"models/{model_name}",
            contents=prompt
        )
        # Add a small delay to avoid hitting rate limits
        time.sleep(2)
        return response.text
    except Exception as e:
        print(f"An error occurred: {e}")
        # Simple retry logic
        time.sleep(5)
        try:
            response = client.models.generate_content(
                model=f"models/{model_name}",
                contents=prompt
            )
            return response.text
        except Exception as e2:
            print(f"Retry failed: {e2}")
            return None

def parse_json_from_llm(llm_output: str) -> dict:
    """Safely parses a JSON string from the LLM's markdown-formatted output."""
    try:
        # The LLM often wraps JSON in ```json ... ```
        if "```json" in llm_output:
            json_str = llm_output.split("```json")[1].split("```")[0].strip()
            return json.loads(json_str)
        else:
            return json.loads(llm_output)
    except (json.JSONDecodeError, IndexError) as e:
        print(f"Error parsing JSON: {e}\nRaw output: {llm_output}")
        return None


# --- Core Agent Functions ---

def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extracts text from a given PDF file."""
    text = ""
    try:
        with open(pdf_path, 'rb') as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text += page.extract_text() or ""
        print(f"Successfully extracted text from {pdf_path.name}")
        # Truncate text to avoid exceeding token limits, focusing on the start
        return text[:20000]
    except Exception as e:
        print(f"Could not read PDF {pdf_path.name}: {e}")
        return None

def get_core_idea(paper_text: str) -> dict:
    """Uses an LLM to extract the core idea and significance from paper text."""
    # Load the prompt from a file or define it here
    prompt_template = """
# PROMPT: Extract Core Research Contribution

**Role:** You are an experienced research scientist in AI with deep expertise in quickly analyzing academic papers.

**Context:** I am providing you with the full text of a research paper from a top-tier conference. Your task is to dissect this text and extract the single most important "core idea" or contribution of the paper. You must also assess its potential significance.
**Paper Text:**
{paper_text}

**Instructions:**
1.  **Read and Analyze:** Carefully read through the provided paper text. Focus on the abstract, introduction, and conclusion to identify the primary problem, proposed solution, and key results.
2.  **Extract the Core Idea:** Summarize the paper's main contribution in 1-2 concise sentences. What is the novel method, unique insight, or key finding that this paper introduces?
3.  **Assess Helpfulness/Significance:** Evaluate the idea's significance on a scale of Low, Medium, or High.
    * **Low:** An incremental improvement or a very niche application.
    * **Medium:** A novel approach to an existing problem or a significant improvement over prior art.
    * **High:** A foundational new concept, a breakthrough result, or something that could open up new research areas.
4.  **Format the Output:** Return your response as a JSON object with the following keys:
    * `core_idea`: (String) The 1-2 sentence summary.
    * `significance`: (String) "Low", "Medium", or "High".

**Example Output:**
{{
  "core_idea": "This paper introduces a novel attention mechanism called 'FlashAttention' that uses tiling to dramatically reduce memory usage and increase speed on GPUs, making it possible to process much longer sequences.",
  "significance": "High"
}}
    """ # Using the full prompt defined above
    prompt = prompt_template.format(paper_text=paper_text)

    response_text = query_llm(prompt)
    if response_text:
        return parse_json_from_llm(response_text)
    return None

def assess_compatibility(base_idea: str, augment_idea: str) -> dict:
    """Uses an LLM to assess the compatibility between two ideas."""
    prompt_template = """
# PROMPT: Assess Compatibility of Research Ideas

**Role:** You are an experienced research scientist in AI, skilled at identifying synergistic connections between different research concepts.

**Context:** I will provide you with two distinct research ideas, a "Base Idea" (B) and an "Augment Idea" (A). Your task is to determine how compatible they are for creating a novel, meaningful research direction. Think about whether combining them is logical, innovative, and likely to yield interesting results.

**Instructions:**
1.  **Analyze Synergy:** Consider the following questions:
    * Does the Augment Idea (A) naturally solve a known limitation of the Base Idea (B)?
    * Could the Base Idea (B) be a new and powerful application area for the Augment Idea (A)?
    * Is the combination conceptually elegant, or does it feel forced and complex?
    * Does the combination unlock new capabilities that neither idea possesses alone?
2.  **Assign Compatibility Level:** Based on your analysis, classify the compatibility into one of four levels: **Strongly, Medium, Low, None**.
3.  **Provide Justification:** Briefly explain your reasoning in a single sentence.
4.  **Format the Output:** Return your response as a JSON object with the following keys:
    * `compatibility`: (String) "High", "Medium", "Low", or "None".
    * `justification`: (String) Your one-sentence rationale.

**Ideas to Assess:**
**Base Idea (B):** {base_idea}

**Augment Idea (A):** {augment_idea}
    """ # Using the full prompt defined above
    prompt = prompt_template.format(base_idea=base_idea, augment_idea=augment_idea)

    response_text = query_llm(prompt)
    if response_text:
        return parse_json_from_llm(response_text)
    return None

def brainstorm_new_ideas(base_idea: str, augment_idea: str) -> dict:
    """Uses a 'max thinking' LLM prompt to brainstorm research directions."""
    prompt_template = """
# PROMPT: Brainstorm Novel Research Directions

**Role:** You are a world-class AI research scientist and principal investigator with a talent for defining groundbreaking research projects. Turn on maximum thinking.

**Context:** We have identified two research ideas that are strongly compatible. Your mission is to brainstorm a novel and impactful research direction that synthesizes these two ideas. Be bold, creative, and rigorous.
**Base Idea (B):** {base_idea}
**Augment Idea (A):** {augment_idea}

**Instructions:**
1.  **Synthesize and Define:** Create a name or a short title for the novel research direction that combines the two ideas.
2.  **Formulate a Research Question:** State a clear, concise, and compelling research question that this new direction would aim to answer.
3.  **Propose a Methodology:** Briefly outline a plausible methodology. What kind of models, datasets, or experiments would be required? How would you combine Idea B and Idea A technically?
4.  **Identify Potential Challenges:** What are the 1-2 biggest technical or theoretical hurdles you anticipate?
5.  **State Expected Impact:** If successful, what would be the primary impact or contribution of this research to the field of AI?
6.  **Format the Output:** Return your response as a JSON object.

**Example Output Structure:**
{{
  "project_title": "Project Title Here",
  "research_question": "...",
  "methodology_outline": "...",
  "potential_challenges": "...",
  "expected_impact": "..."
}}
    """ # Using the full prompt defined above
    prompt = prompt_template.format(base_idea=base_idea, augment_idea=augment_idea)

    # Potentially use a more powerful model for this creative task if available
    response_text = query_llm(prompt, model_name="gemini-2.5-pro")
    if response_text:
        return parse_json_from_llm(response_text)
    return None


# --- Main Orchestration Logic ---

def run_ideation_agent(papers_dir: str, max_papers: int = 10):
    """
    Main function to run the entire research ideation pipeline.
    """
    print("--- Starting Research Ideation Agent ---")
    papers_path = Path(papers_dir)
    pdf_files = list(papers_path.glob("*.pdf"))[:max_papers]

    if len(pdf_files) < 2:
        print("Error: Need at least two PDF files to compare.")
        return

    # 1. Extract core ideas from all papers
    print(f"\n[PHASE 1] Extracting core ideas from {len(pdf_files)} papers...")
    paper_ideas = []
    for pdf in pdf_files:
        text = extract_text_from_pdf(pdf)
        if text:
            idea_data = get_core_idea(text)
            if idea_data:
                # We only consider ideas with medium or high significance
                if idea_data.get('significance') in ['Medium', 'High']:
                    idea_data['source_file'] = pdf.name
                    paper_ideas.append(idea_data)
                else:
                    print(f"Skipping idea from {pdf.name} due to low significance.")
    print(f"Found {len(paper_ideas)} significant ideas.")

    # 2. Assess compatibility for all unique pairs
    print("\n[PHASE 2] Assessing compatibility between ideas...")
    compatible_pairs = []
    # Using permutations to get all (B, A) pairs where B != A
    for idea_b, idea_a in permutations(paper_ideas, 2):
        print(f"\nAssessing: (B) {idea_b['source_file']} + (A) {idea_a['source_file']}")
        compatibility_data = assess_compatibility(
            idea_b['core_idea'], idea_a['core_idea']
        )
        if compatibility_data and compatibility_data.get('compatibility') in ['Strongly', 'Medium']:
            print(f"  -> Found compatible pair! Level: {compatibility_data['compatibility']}")
            compatible_pairs.append({
                "base": idea_b,
                "augment": idea_a,
                "compatibility": compatibility_data
            })

    # 3. Brainstorm for compatible pairs
    print(f"\n[PHASE 3] Brainstorming new research from {len(compatible_pairs)} compatible pairs...")
    final_research_ideas = []
    for pair in compatible_pairs:
        print(f"\nBrainstorming for: (B) {pair['base']['source_file']} + (A) {pair['augment']['source_file']}")
        new_idea = brainstorm_new_ideas(
            pair['base']['core_idea'], pair['augment']['core_idea']
        )
        if new_idea:
            final_research_ideas.append({
                "combination": f"{pair['base']['source_file']} + {pair['augment']['source_file']}",
                "compatibility_level": pair['compatibility']['compatibility'],
                "new_research_proposal": new_idea
            })
            # Print the brainstormed idea neatly
            print(json.dumps(new_idea, indent=2))

    # 4. Save results
    output_file = "research_ideation_results.json"
    with open(output_file, 'w') as f:
        json.dump(final_research_ideas, f, indent=4)

    print(f"\n--- Ideation Complete ---")
    print(f"Results saved to {output_file}")


if __name__ == "__main__":
    # Create a directory named 'papers' and place your PDFs inside it.
    papers_directory = "papers"
    if not os.path.exists(papers_directory):
        os.makedirs(papers_directory)
        print(f"Created directory '{papers_directory}'. Please add your PDF files there.")
    else:
        run_ideation_agent(papers_directory, max_papers=10)
