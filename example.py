"""
Example Usage of AI Text Humanizer

This script demonstrates different ways to use the text humanizer:
1. Direct Python function calls
2. API requests (requires server to be running)
3. Batch processing
"""

import requests
import json


def example_direct_usage():
    """Example 1: Direct Python usage"""
    print("\n" + "="*60)
    print("EXAMPLE 1: Direct Python Usage")
    print("="*60)

    from humanizer import humanize_text

    # Sample AI-generated text
    ai_text = """
    Artificial intelligence has the capability to revolutionize numerous industries.
    It can assist organizations in optimizing their operations and enhancing productivity.
    Additionally, it demonstrates significant potential in healthcare applications.
    Machine learning algorithms can analyze vast amounts of data to identify patterns.
    """

    print("\n📝 Original Text:")
    print(ai_text)

    print("\n⚙️  Processing with 'medium' intensity...")

    # Humanize the text
    humanized = humanize_text(ai_text, intensity="medium", use_model=False)

    print("\n✨ Humanized Text:")
    print(humanized)

    print("\n" + "-"*60)


def example_api_usage():
    """Example 2: API usage (requires server to be running)"""
    print("\n" + "="*60)
    print("EXAMPLE 2: API Usage")
    print("="*60)

    # Sample text
    ai_text = """
    The implementation of advanced technologies requires substantial investment.
    Organizations must utilize appropriate resources to obtain optimal results.
    Furthermore, it is essential to maintain continuous monitoring of performance metrics.
    """

    print("\n📝 Original Text:")
    print(ai_text)

    # API endpoint
    url = "http://localhost:5000/api/humanize"

    # Request payload
    payload = {
        "text": ai_text,
        "intensity": "high"
    }

    print("\n⚙️  Sending request to API...")

    try:
        # Make API request
        response = requests.post(url, json=payload, timeout=30)

        if response.status_code == 200:
            result = response.json()

            if result['success']:
                print("\n✨ Humanized Text:")
                print(result['humanized_text'])

                print("\n📊 Statistics:")
                print(f"  Original: {result['stats']['original_words']} words, {result['stats']['original_length']} characters")
                print(f"  Humanized: {result['stats']['humanized_words']} words, {result['stats']['humanized_length']} characters")
            else:
                print(f"\n❌ Error: {result.get('error', 'Unknown error')}")
        else:
            print(f"\n❌ HTTP Error: {response.status_code}")

    except requests.exceptions.ConnectionError:
        print("\n❌ Error: Could not connect to the server.")
        print("   Make sure the Flask server is running:")
        print("   python app.py")
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")

    print("\n" + "-"*60)


def example_batch_processing():
    """Example 3: Batch processing via API"""
    print("\n" + "="*60)
    print("EXAMPLE 3: Batch Processing")
    print("="*60)

    # Multiple texts
    texts = [
        "Artificial intelligence can assist in automating repetitive tasks.",
        "Machine learning models require substantial training data.",
        "Organizations must implement appropriate security measures."
    ]

    print("\n📝 Processing 3 texts in batch...")

    url = "http://localhost:5000/api/batch"
    payload = {
        "texts": texts,
        "intensity": "medium"
    }

    try:
        response = requests.post(url, json=payload, timeout=60)

        if response.status_code == 200:
            result = response.json()

            if result['success']:
                print(f"\n✅ Successfully processed {result['total']} texts\n")

                for i, item in enumerate(result['results'], 1):
                    if item['success']:
                        print(f"Text {i}:")
                        print(f"  Original:  {item['original_text']}")
                        print(f"  Humanized: {item['humanized_text']}\n")
                    else:
                        print(f"Text {i}: ❌ {item.get('error', 'Unknown error')}\n")
            else:
                print(f"\n❌ Error: {result.get('error', 'Unknown error')}")
        else:
            print(f"\n❌ HTTP Error: {response.status_code}")

    except requests.exceptions.ConnectionError:
        print("\n❌ Error: Could not connect to the server.")
        print("   Make sure the Flask server is running:")
        print("   python app.py")
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")

    print("\n" + "-"*60)


def example_different_intensities():
    """Example 4: Compare different intensities"""
    print("\n" + "="*60)
    print("EXAMPLE 4: Comparing Intensities")
    print("="*60)

    from humanizer import humanize_text

    ai_text = "The organization must utilize appropriate methodologies to optimize operational efficiency."

    print("\n📝 Original Text:")
    print(ai_text)

    print("\n" + "-"*60)

    for intensity in ['low', 'medium', 'high']:
        print(f"\n🔧 Intensity: {intensity.upper()}")
        humanized = humanize_text(ai_text, intensity=intensity, use_model=False)
        print(f"Result: {humanized}")

    print("\n" + "-"*60)


def main():
    """Run all examples"""
    print("\n")
    print("╔" + "="*58 + "╗")
    print("║" + " "*58 + "║")
    print("║" + "  AI TEXT HUMANIZER - EXAMPLE USAGE".center(58) + "║")
    print("║" + " "*58 + "║")
    print("╚" + "="*58 + "╝")

    print("\nThis script demonstrates different ways to use the humanizer.")
    print("\nChoose an example to run:")
    print("  1. Direct Python usage (no server needed)")
    print("  2. API usage (requires server running)")
    print("  3. Batch processing (requires server running)")
    print("  4. Compare different intensities (no server needed)")
    print("  5. Run all examples")

    try:
        choice = input("\nEnter your choice (1-5): ").strip()

        if choice == '1':
            example_direct_usage()
        elif choice == '2':
            example_api_usage()
        elif choice == '3':
            example_batch_processing()
        elif choice == '4':
            example_different_intensities()
        elif choice == '5':
            example_direct_usage()
            example_different_intensities()
            print("\n⚠️  Starting API examples (make sure server is running)...")
            input("Press Enter to continue...")
            example_api_usage()
            example_batch_processing()
        else:
            print("\n❌ Invalid choice. Please run the script again.")

    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")

    print("\n✅ Done!\n")


if __name__ == "__main__":
    main()
