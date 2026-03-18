from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader('FedEx Medtronic BRD.pdf')
documents = loader.load()
