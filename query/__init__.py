"""Query language, planner and executor for the multimodal database.

    from query import Database, Executor
    db = Database.open(".")
    res = Executor(db).run("FIND IMAGE WHERE camera = 'drone' LIMIT 5")
    print(res.rows, res.plan.explain(), res.stats)
"""
from .ast import FindQuery, GetQuery, Predicate, SimilarTo
from .engine import Database, Statistics, VectorSpace
from .executor import ExecutionError, Executor, Result
from .lexer import QuerySyntaxError
from .parser import parse
from .planner import Plan, PlanError, Planner

__all__ = ["parse", "Database", "Statistics", "VectorSpace", "Executor", "Result", "Plan",
           "Planner", "PlanError", "ExecutionError", "QuerySyntaxError", "FindQuery",
           "GetQuery", "Predicate", "SimilarTo"]
