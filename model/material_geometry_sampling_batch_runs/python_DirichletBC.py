
try:
    import ogs.callbacks as OpenGeoSys
except ModuleNotFoundError:
    import OpenGeoSys

class BCConcentration(OpenGeoSys.BoundaryCondition):
    def getDirichletBCValue(self, _t, coords, _node_id, _primary_vars):
        _x, _y, z = coords

        if z == 0.0:
            return (True, 0.0)

        if z == -162.5:
            # continuous release
            return (True, 0.0022)

        # no Dirichlet BC
        return (False, 0.0)

bc_c = BCConcentration()
