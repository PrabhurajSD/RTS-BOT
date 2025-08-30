import json
import sys

def test_json_integrity():
    """Test the integrity and structure of the converted JSON data"""
    print("=== JSON DATA INTEGRITY TEST ===")
    
    try:
        # Load the JSON file
        with open('rts_services_data.json', 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print("✅ JSON file loaded successfully")
        
        # Test metadata
        required_metadata = ['total_departments', 'total_services', 'total_documents', 'source']
        for field in required_metadata:
            if field not in data['metadata']:
                print(f"❌ Missing metadata field: {field}")
                return False
        print("✅ Metadata structure is correct")
        
        # Test departments structure
        if 'departments' not in data:
            print("❌ Missing departments key")
            return False
        
        # Count actual departments and services
        actual_departments = len(data['departments'])
        actual_services = 0
        actual_documents = 0
        
        for dept_name, dept_data in data['departments'].items():
            # Test department structure
            required_dept_fields = ['name', 'service_count', 'services']
            for field in required_dept_fields:
                if field not in dept_data:
                    print(f"❌ Missing department field '{field}' in {dept_name}")
                    return False
            
            # Test services structure
            for service_name, service_data in dept_data['services'].items():
                required_service_fields = ['name', 'document_count', 'documents', 'searchable_text']
                for field in required_service_fields:
                    if field not in service_data:
                        print(f"❌ Missing service field '{field}' in {service_name}")
                        return False
                
                actual_services += 1
                actual_documents += service_data['document_count']
        
        # Verify counts match metadata
        if actual_departments != data['metadata']['total_departments']:
            print(f"❌ Department count mismatch: {actual_departments} vs {data['metadata']['total_departments']}")
            return False
        
        if actual_services != data['metadata']['total_services']:
            print(f"❌ Service count mismatch: {actual_services} vs {data['metadata']['total_services']}")
            return False
        
        if actual_documents != data['metadata']['total_documents']:
            print(f"❌ Document count mismatch: {actual_documents} vs {data['metadata']['total_documents']}")
            return False
        
        print("✅ All counts match metadata")
        print("✅ All required fields present")
        
        # Test searchable text quality
        print("\n=== SEARCHABLE TEXT QUALITY TEST ===")
        sample_count = 0
        for dept_name, dept_data in data['departments'].items():
            for service_name, service_data in dept_data['services'].items():
                searchable_text = service_data['searchable_text']
                
                # Check if searchable text contains key information
                if dept_name not in searchable_text:
                    print(f"❌ Department name missing in searchable text for {service_name}")
                    return False
                
                if service_name not in searchable_text:
                    print(f"❌ Service name missing in searchable text for {service_name}")
                    return False
                
                if len(service_data['documents']) > 0 and 'Required documents:' not in searchable_text:
                    print(f"❌ Documents section missing in searchable text for {service_name}")
                    return False
                
                sample_count += 1
                if sample_count >= 5:  # Test first 5 services
                    break
            if sample_count >= 5:
                break
        
        print("✅ Searchable text quality verified")
        
        # Test RAG readiness
        print("\n=== RAG READINESS TEST ===")
        
        # Test 1: Can find specific service
        test_dept = list(data['departments'].keys())[0]
        test_service = list(data['departments'][test_dept]['services'].keys())[0]
        
        found_service = data['departments'][test_dept]['services'][test_service]
        if found_service['name'] != test_service:
            print(f"❌ Service lookup failed for {test_service}")
            return False
        
        print("✅ Service lookup works correctly")
        
        # Test 2: Can extract documents
        if len(found_service['documents']) != found_service['document_count']:
            print(f"❌ Document count mismatch in {test_service}")
            return False
        
        print("✅ Document extraction works correctly")
        
        # Test 3: Searchable text is meaningful
        if len(found_service['searchable_text']) < 50:  # Minimum meaningful length
            print(f"❌ Searchable text too short for {test_service}")
            return False
        
        print("✅ Searchable text is meaningful")
        
        print("\n🎉 ALL TESTS PASSED! JSON data is ready for RAG chatbot development.")
        return True
        
    except FileNotFoundError:
        print("❌ JSON file not found")
        return False
    except json.JSONDecodeError as e:
        print(f"❌ JSON decode error: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

if __name__ == "__main__":
    success = test_json_integrity()
    sys.exit(0 if success else 1)
