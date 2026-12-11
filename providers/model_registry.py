class ModelRegistry:
    def __init__(self):
        self.model_registry = {}

    def register(self, provider, model_name, adapter):

        self.model_registry[(provider, model_name)] = adapter

    def get_model(self, provider, model_name):
        return self.model_registry[(provider, model_name)]
