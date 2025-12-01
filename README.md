
# IntRest AI Microservice

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

IntRest AI Microservice is a FastAPI-based AI service for food-related tasks, including ingredient extraction from dish descriptions, nutrient calculation, allergen/diet labeling, and more. It leverages AI agents, Retrieval-Augmented Generation (RAG) with vector databases (Chroma), Redis for caching, and OpenAI models for intelligent processing.

The service processes food queries to extract ingredients, compute nutritional values (with cooking method adjustments via retention/yield factors), and generate labels. It's designed for scalability, with caching to optimize repeated queries and logging for debugging.

## Features

- **Ingredient Extraction**: Parse dish names/descriptions into structured ingredient lists with amounts, units, and sub-ingredients.
- **Nutrient Calculation**: Compute nutrients for dishes/ingredients using USDA data, applying cooking adjustments (e.g., boiled, grilled).
- **Labeling**: Generate allergen and diet labels (e.g., vegan, gluten-free).
- **RAG Integration**: Semantic search over food databases for accurate matching.
- **Caching**: Redis-based caching for queries, ingredients, and full results to reduce API costs and latency.
- **Logging**: All operations logged to `data/log.txt` for traceability.
- **Batch Processing**: Efficient handling of multiple queries in parallel.
- **Docker Support**: Containerize the service for easy deployment.

## Requirements

- Python 3.12+
- Redis server (localhost:6379 by default)
- OpenAI API key (set in `.env`)
- Optional: Docker for containerization

## Installation

1. **Clone the Repository**:
   ```bash
   git clone <repository-url>
   cd ai-services
   ```

2. **Set Up Virtual Environment**:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1  # On Windows
   # source venv/bin/activate  # On Linux/macOS
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Variables**:
   Create a `.env` file in the root with:
   ```
   OPENAI_API_KEY=your-openai-key
   REDIS_HOST=localhost  # Optional, default: localhost
   REDIS_PORT=6379       # Optional, default: 6379
   REDIS_PASSWORD=your-redis-password  # Optional
   CACHE_EXPIRY=86400    # Optional, default: 24 hours
   ```

5. **Start Redis** (if not running):
   - Install Redis if needed (e.g., via Chocolatey on Windows: `choco install redis-64`).
   - Run: `redis-server` (or use Docker: `docker run -p 6379:6379 redis`).

6. **Pre-load Vector Databases**:
   - The app auto-loads them on startup (see `main.py` lifespan).

## Usage

1. **Run the Service**:
   ```powershell
   .\venv\Scripts\Activate.ps1
   python main.py  # Or uvicorn main:app --reload
   ```
   - Access API docs at `http://localhost:8000/docs`.

2. **Key Endpoints**:
   - **POST /extract-ingredients**: Extract ingredients from a dish description.
     - Input: `{ "dish_name": "Chicken Curry", "description": "Spicy chicken with coconut milk", "cuisine_type": "Indian" }`
     - Output: Structured ingredients list.
   - **POST /calculate-nutrients**: Compute nutrients for given ingredients.
   - **POST /extract-ingredients-and-calculate-nutrients**: Combined extraction + nutrients.
   - **POST /generate-allergen-labels**: Allergen labeling.
   - **POST /generate-diet-labels**: Diet labeling (e.g., vegan, keto).
   - **GET /health**: Health check.

3. **Example Query (via curl)**:
   ```bash
   curl -X POST "http://localhost:8000/extract-ingredients-and-calculate-nutrients" \
        -H "Content-Type: application/json" \
        -d '{"dish_name": "Chicken Salad", "description": "Grilled chicken with lettuce and dressing", "cuisine_type": "American", "source": "usda"}'
   ```

4. **Reset Redis Cache**:
   - Run the utility script:
     ```powershell
     .\venv\Scripts\Activate.ps1
     python utils/reset_redis_cache.py
     ```

## Project Structure

Here's a breakdown of the folders and key scripts:

### Root Level
- **`main.py`** (481 lines): The core FastAPI application. Defines API routes for ingredient extraction, nutrient calculation, labeling, and combined pipelines. Handles caching with Redis, cost computation, and app lifecycle (e.g., pre-loading vector DBs).
- **`Dockerfile`** (30 lines): Dockerfile for containerizing the service. Installs dependencies and runs the FastAPI app.
- **`requirements.txt`**: List of Python dependencies (e.g., FastAPI, Uvicorn, LangChain, OpenAI, Redis).
- **`.env`**: Environment variables (not in repo; create locally for API keys and configs).
- **`logging_config.py`** (44 lines): Centralized logging setup. Configures a logger that writes to `data/log.txt` and console. Used across scripts for consistent logging.
- **`reset_redis_cache.py`** (moved to utils/; see below).

### `app/` Folder
Core application logic, including AI agents and models.
- **`main.py`** (475 lines): Defines additional app logic or endpoints (Note: Potential overlap with root `main.py`; verify usage).
- **`models/schemas.py`**: Pydantic models for API schemas (e.g., IngredientExtractionInput, NutrientOutput).
- **`agents/`** Subfolder: AI agents for specific tasks.
  - `custom_ingred_find.py` (238 lines): Direct ingredient extraction using structured LLM output. Handles caching and cost estimation.
  - `custom_nutrient_calc.py` (137 lines): Custom nutrient calculation logic, including batch queries to RAG and summing nutrients.
  - `ingredient_agent.py` (83 lines): Agent for ingredient decomposition and extraction.
  - `labeling_agent.py`: Agents for allergen and diet labeling.
  - `nutrient_agent.py`: Nutrient-related agents.
  - `nutrient_calc.py` and `nutrient_calc_single.py`: Nutrient calculation agents.
  - `nutrient_calculator/agent.py`: Sub-agent for nutrient computations.
- **`myagents/`** Subfolder: Additional/custom agents.
  - `ingredient_agent.py`, `labeling_agent.py`, `nutrient_agent.py`, `nutrient_matcher.py`: Variants or extensions of agents in `agents/`.
- **`vector_data/`** Subfolder: Vector data handling.
  - `build_index.py`, `embedding_generator.py`, `food_ids.json`: Scripts for generating embeddings and indexes.

### `Create_KB/` Folder
Scripts for creating knowledge bases and vector databases.
- `create_vectordb.py`: Main script to create vector DBs.
- `csv_to_jsonl.py`: Convert CSV to JSONL format.
- `integrate_csv.py`: Integrate CSV data.
- `simple_vectordb.py`: Simplified vector DB creation.

### `data/` Folder
Data storage, including vector DBs and logs.
- **`log.txt`**: Log file for all service operations (generated by `logging_config.py`).
- **`vectorDBs/`** Subfolder: Chroma vector databases.
  - `chromadb_init_without_branded_food/`: Main food DB without branded items.
  - `chromadb_retention/`: Retention factors DB.
  - `chromadb_yield/`: Yield factors DB.
  - ZIP archives for backups.
- **`without_branded_food_completed.json`** (21k+ lines): JSON data file of food items without branded products.

### `RAG/` Folder
Retrieval-Augmented Generation system for semantic search over food data.
- **`rag_system.py`** (1586 lines): Core RAG logic, including embedding, vector search (Chroma + BM25), LLM integration for selection, retention/yield calculations, batch processing, and cost tracking.
- **`rag_gradio.py`**: Gradio-based UI for RAG testing.
- **`rag_system_single.py`**: Single-query version of RAG.
- **`rag_config.yaml`**: Configuration for RAG (e.g., prompts, models).

### `utils/` Folder
Utility scripts and helpers.
- **`__init__.py`** (6 lines): Makes `utils/` a package.
- **`reset_redis_cache.py`** (37 lines): Script to flush Redis caches (DBs 0,1,2). Run with `python utils/reset_redis_cache.py`.

### `venv/` Folder
Virtual environment (gitignore this). Contains installed packages, scripts (e.g., activate.bat), and site-packages.

## Configuration

- **Logging**: All prints replaced with logging to `data/log.txt`. Configure levels in `logging_config.py`.
- **Redis**: Caches queries/results. Reset with `utils/reset_redis_cache.py`.
- **OpenAI**: Set `OPENAI_API_KEY` in `.env`. Models like GPT-4o-mini or GPT-5 used for agents/RAG.
- **Vector DBs**: Stored in `data/vectorDBs/`. Pre-loaded on app start.

## Development

- **Linting**: Use `ruff` or similar (no errors reported in recent changes).
- **Testing**: Access `/docs` for Swagger UI to test endpoints.
- **Debugging**: Check `data/log.txt` for detailed logs.

## Contributing

Fork the repo, create a branch, submit a PR. Issues welcome!

## License

MIT License. See [LICENSE](LICENSE) for details.

---

*Generated on Saturday Nov 29, 2025. For questions, open an issue.*
