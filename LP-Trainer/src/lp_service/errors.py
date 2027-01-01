"""A stable location for validation problems from graph, resources and runtime."""


class Problem(ValueError):
    def __init__(self, message: str, *, code="invalid", status=422, node="", field="", port=""):
        self.status = status
        self.info = {"code": code, "message": message, "node": node, "field": field, "port": port}
        super().__init__(message)


def require(condition, message, **details):
    if not condition:
        raise Problem(message, **details)
