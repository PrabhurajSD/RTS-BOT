import pandas as pd
import json
from collections import defaultdict

def analyze_excel_structure():
    """Analyze the Excel file structure and data"""
    print("=== EXCEL FILE ANALYSIS ===")
    
    # Read the Excel file
    df = pd.read_excel('RTS Service Wise Doc List.xlsx')
    
    print(f"Total rows: {len(df)}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"Data types: {df.dtypes.to_dict()}")
    
    # Check for missing values
    print(f"\nMissing values per column:")
    print(df.isnull().sum())
    
    # Analyze unique values
    print(f"\nUnique departments: {df['Department Name'].nunique()}")
    print(f"Unique services: {df['Service Name'].nunique()}")
    
    # Show department distribution
    print(f"\nDepartment distribution:")
    dept_counts = df['Department Name'].value_counts()
    print(dept_counts)
    
    # Show sample data
    print(f"\nSample data (first 10 rows):")
    print(df.head(10).to_string())
    
    return df

def convert_to_rag_json(df):
    """Convert Excel data to JSON format optimized for RAG chatbot"""
    print("\n=== CONVERTING TO RAG-FRIENDLY JSON ===")
    
    # Group by department and service
    rag_data = defaultdict(lambda: defaultdict(list))
    
    for _, row in df.iterrows():
        dept = row['Department Name'].strip()
        service = row['Service Name'].strip()
        document = row['Documents'].strip()
        
        if pd.notna(dept) and pd.notna(service) and pd.notna(document):
            rag_data[dept][service].append(document)
    
    # Convert to regular dict and create RAG-optimized structure
    result = {
        "metadata": {
            "total_departments": len(rag_data),
            "total_services": sum(len(services) for services in rag_data.values()),
            "total_documents": sum(len(docs) for dept in rag_data.values() for docs in dept.values()),
            "source": "RTS Service Wise Doc List.xlsx"
        },
        "departments": {}
    }
    
    # Structure for RAG chatbot
    for dept_name, services in rag_data.items():
        dept_info = {
            "name": dept_name,
            "service_count": len(services),
            "services": {}
        }
        
        for service_name, documents in services.items():
            service_info = {
                "name": service_name,
                "document_count": len(documents),
                "documents": documents,
                # Create searchable text for RAG
                "searchable_text": f"Department: {dept_name}. Service: {service_name}. Required documents: {', '.join(documents)}"
            }
            dept_info["services"][service_name] = service_info
        
        result["departments"][dept_name] = dept_info
    
    return result

def save_json(data, filename):
    """Save data to JSON file"""
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"\nJSON file saved as: {filename}")

def main():
    # Analyze the Excel file
    df = analyze_excel_structure()
    
    # Convert to RAG-friendly JSON
    rag_json = convert_to_rag_json(df)
    
    # Save the JSON file
    save_json(rag_json, 'rts_services_data.json')
    
    # Print summary
    print(f"\n=== CONVERSION SUMMARY ===")
    print(f"Total departments processed: {rag_json['metadata']['total_departments']}")
    print(f"Total services processed: {rag_json['metadata']['total_services']}")
    print(f"Total documents processed: {rag_json['metadata']['total_documents']}")
    
    # Show sample of converted data
    print(f"\n=== SAMPLE CONVERTED DATA ===")
    sample_dept = list(rag_json['departments'].keys())[0]
    print(f"Sample department: {sample_dept}")
    sample_service = list(rag_json['departments'][sample_dept]['services'].keys())[0]
    print(f"Sample service: {sample_service}")
    print(f"Documents: {rag_json['departments'][sample_dept]['services'][sample_service]['documents']}")

if __name__ == "__main__":
    main()
