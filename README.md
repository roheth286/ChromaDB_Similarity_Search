# ChromaDB Similarity Search

This project demonstrates semantic search and metadata filtering with ChromaDB using employee data.

## Project Structure

- `src/similarity_employeedata.py` - main script
- `requirements.txt` - Python dependencies

## Setup

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Run

From the project root, run:

```bash
python src/similarity_employeedata.py
```

## Example

The script uses example queries such as:

```text
Python developer with web developer experience
```

It also runs metadata filtering and a combined semantic search plus metadata filter query.

## Sample Output

```text
============================================================
OUTPUT 1: Semantic Search Results
Query: 'Python developer with web developer experience'
============================================================
  1. ...
  2. ...
  3. ...
```

The exact results can vary slightly depending on the installed ChromaDB and embedding model versions.