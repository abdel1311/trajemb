# trajemb

## Setup
### Install Dependencies 
#### Option 1: uv (uses `pyproject.toml`)

  ```
  uv sync
  ```

#### Option 2: pip (uses `requirements.txt`)

  ```
  pip install -r requirements.txt
  ```

### Dataset

- Get the inD dataset from https://levelxdata.com/ind-dataset/.
- Set `IND_FOLDER` to the folder that contains the extracted dataset in the `.env` file, for example:

  ```bash
  IND_FOLDER="~/datasets/inD-dataset-v1.1/data/"
  ```
- run `db_aquisition.py` to generate the database 