
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(timeout=30.0, max_retries=1)

try:
    response = client.responses.create(
        model="gpt-5.5",
        input="Reply with exactly: API connection works."
    )
    print("API bağlantısı başarılı!")
    print(response.output_text)

except Exception as error:
    print("API bağlantısı başarısız.")
    print(type(error).__name__)
    print(str(error))
