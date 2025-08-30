import json

def print_summary():
    """Print a summary of the converted JSON data"""
    with open('rts_services_data.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print("=== RTS SERVICES DATA SUMMARY ===")
    print(f"Source: {data['metadata']['source']}")
    print(f"Total Departments: {data['metadata']['total_departments']}")
    print(f"Total Services: {data['metadata']['total_services']}")
    print(f"Total Documents: {data['metadata']['total_documents']}")
    
    print("\n=== DEPARTMENT BREAKDOWN ===")
    for dept_name, dept_data in data['departments'].items():
        print(f"\n{dept_name}:")
        print(f"  Services: {dept_data['service_count']}")
        total_docs = sum(service['document_count'] for service in dept_data['services'].values())
        print(f"  Total Documents: {total_docs}")
        
        print("  Services:")
        for service_name, service_data in dept_data['services'].items():
            print(f"    - {service_name} ({service_data['document_count']} documents)")
    
    print("\n=== SAMPLE SEARCHABLE TEXT ===")
    # Show a few examples of searchable text
    count = 0
    for dept_name, dept_data in data['departments'].items():
        for service_name, service_data in dept_data['services'].items():
            if count < 3:  # Show first 3 examples
                print(f"\nExample {count + 1}:")
                print(f"Department: {dept_name}")
                print(f"Service: {service_name}")
                print(f"Documents: {', '.join(service_data['documents'][:3])}...")
                count += 1
            else:
                break
        if count >= 3:
            break

if __name__ == "__main__":
    print_summary()
