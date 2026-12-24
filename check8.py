from ml.department_classifier import DepartmentClassifier
dc = DepartmentClassifier()
pred = dc.predict('water pipe leaking in the street')
print('Department prediction:', pred)
print('PASS' if pred else 'FAIL - no prediction returned')
