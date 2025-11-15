import subprocess
import pandas as pd
import os
import joblib
import shutil
import sys
import json
import google.generativeai as genai

ck_jar_path = 'ck-0.7.1.jar'
ck_output_folder = 'ck_output'

genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

# Pick a Gemini model (e.g., gemini-1.5-flash or gemini-1.5-pro)
gemini_model = genai.GenerativeModel("gemini-1.5-flash")

def delete_folder_if_exists(folder):
    os.path.exists(folder) and shutil.rmtree(folder)

def get_base_class_name(class_path):
    if "." not in class_path:
        return class_path
    return class_path.split(".")[-1]

def extract_class_code(file_path, class_name):
    """Extract the code of a specific class from a Java file."""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        inside_class = False
        brace_count = 0
        class_code = []

        for line in lines:
            # detect start of class definition
            if not inside_class and f"class {class_name}" in line:
                inside_class = True
                brace_count += line.count("{") - line.count("}")
                class_code.append(line)
                continue

            if inside_class:
                class_code.append(line)
                brace_count += line.count("{") - line.count("}")
                if brace_count == 0:  # class ended
                    break

        return "".join(class_code).strip() if class_code else None
    except Exception as e:
        return None


def generate_suggestion(smell, class_name, file_path):
    """Use Gemini LLM to generate suggestion for a given smell using actual class code."""
    class_code = extract_class_code(file_path, class_name)

    if not class_code:
        class_code = f"(Could not extract code for {class_name})"

    prompt = f"""
    Explain in plain terms (no code) how to address the **{smell}** codesmell in this Java class. 
    Focus on high-level refactoring steps and give the result in bullet points with numbering 1,2,3..

    --- Java Class Code ---
    {class_code}
    -----------------------
    """

    try:
        response = gemini_model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return f"Suggestion unavailable (error: {e})"


def code_smell_detection(java_code_folder, codesmell):
    print(f"Running Code Smell Detection ({codesmell})...")

    preprocessing_pipeline_path = os.path.join(os.path.dirname(__file__), 'output', codesmell, 'preprocessing_pipeline.joblib')
    selected_features_path = os.path.join(os.path.dirname(__file__), 'output', codesmell, 'selected_features.joblib')
    final_model_path = os.path.join(os.path.dirname(__file__), 'output', codesmell, 'final_model.joblib')

    try:
        loaded_pipeline = joblib.load(preprocessing_pipeline_path)
        selected_features = joblib.load(selected_features_path)
        loaded_model = joblib.load(final_model_path)

        new_data = pd.read_csv(os.path.join(ck_output_folder, "class.csv"))

        missing_features = [feature for feature in selected_features if feature not in new_data.columns]
        if missing_features:
            print(f"Error: Missing features in CK output: {missing_features}")
            return []

        numerical_cols = new_data.select_dtypes(include=['number']).columns.tolist()
        new_data[numerical_cols] = loaded_pipeline.transform(new_data[numerical_cols])
        new_data_final = new_data[selected_features]
        predictions = loaded_model.predict(new_data_final)

        code_smell_classes = []
        for index, prediction in enumerate(predictions):
            class_name = get_base_class_name(new_data['class'].iloc[index])
            file = new_data['file'].iloc[index]
            if prediction == 1:
                suggestion = generate_suggestion(codesmell, class_name, file)
                code_smell_classes.append({
                    'file': file,
                    'class': class_name,
                    'smell': codesmell,
                    'suggestion': suggestion
                })

        print(f"Found {len(code_smell_classes)} classes with {codesmell}")
        return code_smell_classes

    except FileNotFoundError as e:
        print(f"Error: Could not find saved model or features: {e.filename}")
        return []
    except Exception as e:
        print(f"An error occurred during prediction: {e}")
        return []

def run_ck(java_code_folder):
    print("Running CK tool to extract metrics...")
    os.makedirs(ck_output_folder, exist_ok=True)
    ck_command = ['java', '-jar', os.path.join(os.path.dirname(__file__), ck_jar_path),
                  java_code_folder, 'false', '0', 'false']

    try:
        subprocess.run(ck_command, check=True, capture_output=True, text=True, cwd=ck_output_folder)
        print(f"CK tool finished. Output files saved in: {ck_output_folder}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error running CK tool: {e}")
        print(f"Stdout: {e.stdout}")
        print(f"Stderr: {e.stderr}")
        return False

def main(java_code_folder, codesmell):
    ck_successful = run_ck(java_code_folder)
    if not ck_successful:
        delete_folder_if_exists(ck_output_folder)
        return []

    code_smell_classes = code_smell_detection(java_code_folder, codesmell)
    delete_folder_if_exists(ck_output_folder)
    return code_smell_classes

try:
    target_folder = sys.argv[1]
    codesmell_type = sys.argv[2]
    code_smell_classes = main(java_code_folder=target_folder, codesmell=codesmell_type)
    print(json.dumps(code_smell_classes))
except Exception as e:
    print(f'Error occurred: {e}')
    print(json.dumps([]))
