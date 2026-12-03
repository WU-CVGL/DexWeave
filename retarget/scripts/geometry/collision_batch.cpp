// Copy Coal's existing contacts into owned NumPy arrays without Python objects per contact.
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <boost/python.hpp>
#include <coal/collision_data.h>
#include <coal/distance.h>
#include <numpy/arrayobject.h>
#include <mujoco/mujoco.h>
#include <map>
#include <igl/fast_winding_number.h>
#include <type_traits>

namespace bp = boost::python;

bp::object array(npy_intp count, int columns, int type) {
    npy_intp shape[] = {count, columns};
    PyObject* value = PyArray_SimpleNew(columns == 1 ? 1 : 2, shape, type);
    if (!value) bp::throw_error_already_set();
    return bp::object(bp::handle<>(value));
}

bp::tuple contact_arrays(const coal::CollisionResult& result) {
    const npy_intp count = static_cast<npy_intp>(result.numContacts());
    bp::object faces = array(count, 1, NPY_INT64), distances = array(count, 1, NPY_DOUBLE);
    bp::object points = array(count, 3, NPY_DOUBLE), normals = array(count, 3, NPY_DOUBLE);
    auto* f = static_cast<npy_int64*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(faces.ptr())));
    auto* d = static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(distances.ptr())));
    auto* p = static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(points.ptr())));
    auto* n = static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(normals.ptr())));
    for (npy_intp i = 0; i < count; ++i) {
        const coal::Contact& contact = result.getContact(static_cast<size_t>(i));
        f[i] = contact.b2; d[i] = contact.penetration_depth;
        for (int axis = 0; axis < 3; ++axis) {
            p[3 * i + axis] = contact.nearest_points[0][axis];
            n[3 * i + axis] = contact.normal[axis];
        }
    }
    return bp::make_tuple(faces, distances, points, normals);
}


bp::tuple convex_distances(bp::dict shapes, bp::dict transforms, bp::object pairs, const coal::DistanceRequest& request, coal::DistanceResult& result) {
    PyObject* values = PyArray_FROM_OTF(pairs.ptr(), NPY_INT64, NPY_ARRAY_CARRAY_RO);
    if (!values) bp::throw_error_already_set();
    bp::object owned{bp::handle<>(values)};
    auto* indices = reinterpret_cast<PyArrayObject*>(values);
    if (PyArray_NDIM(indices) != 2 || PyArray_DIM(indices, 1) != 2) {
        PyErr_SetString(PyExc_ValueError, "Expected N by 2 collision geom pairs"); bp::throw_error_already_set();
    }
    std::map<npy_int64, const coal::CollisionGeometry*> geometries;
    std::map<npy_int64, coal::Transform3s> poses;
    bp::list keys = transforms.keys();
    for (Py_ssize_t i = 0; i < bp::len(keys); ++i) {
        bp::object key = keys[i]; const npy_int64 index = bp::extract<npy_int64>(key);
        geometries.emplace(index, bp::extract<const coal::CollisionGeometry*>(shapes[key]));
        poses.emplace(index, bp::extract<coal::Transform3s>(transforms[key]));
    }
    const npy_intp count = PyArray_DIM(indices, 0);
    const auto* pairs_data = static_cast<const npy_int64*>(PyArray_DATA(indices));
    for (npy_intp i = 0; i < 2 * count; ++i) if (!poses.count(pairs_data[i])) {
        PyErr_SetString(PyExc_IndexError, "Collision pair lacks a geom transform"); bp::throw_error_already_set();
    }
    bp::object distances = array(count, 1, NPY_DOUBLE), points = array(count, 6, NPY_DOUBLE), normals = array(count, 3, NPY_DOUBLE);
    auto* d = static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(distances.ptr())));
    auto* p = static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(points.ptr())));
    auto* n = static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(normals.ptr())));
    for (npy_intp i = 0; i < count; ++i) {
        const auto left = pairs_data[2 * i], right = pairs_data[2 * i + 1];
        result.clear();
        d[i] = coal::distance(geometries.at(left), poses.at(left), geometries.at(right), poses.at(right), request, result);
        for (int axis = 0; axis < 3; ++axis) {
            p[6 * i + axis] = result.nearest_points[0][axis]; p[6 * i + 3 + axis] = result.nearest_points[1][axis];
            n[3 * i + axis] = result.normal[axis];
        }
    }
    return bp::make_tuple(distances, points, normals);
}

bp::object point_jacobians(bp::object model, bp::object data, bp::object points, bp::object bodies) {
    static_assert(std::is_same<mjtNum, double>::value, "Collision Jacobians require double precision MuJoCo");
    bp::object mujoco = bp::import("mujoco");
    bp::object model_type = mujoco.attr("MjModel"), data_type = mujoco.attr("MjData");
    if (PyObject_IsInstance(model.ptr(), model_type.ptr()) != 1 || PyObject_IsInstance(data.ptr(), data_type.ptr()) != 1) {
        PyErr_SetString(PyExc_TypeError, "Expected MuJoCo model and data objects"); bp::throw_error_already_set();
    }
    const uintptr_t model_address = bp::extract<uintptr_t>(model.attr("_address"));
    if (model_address != bp::extract<uintptr_t>(data.attr("model").attr("_address"))()) {
        PyErr_SetString(PyExc_ValueError, "Collision model and data must match"); bp::throw_error_already_set();
    }
    const auto* m = reinterpret_cast<const mjModel*>(model_address);
    const auto* d = reinterpret_cast<const mjData*>(bp::extract<uintptr_t>(data.attr("_address"))());
    PyObject* point_values = PyArray_FROM_OTF(points.ptr(), NPY_DOUBLE, NPY_ARRAY_CARRAY_RO);
    if (!point_values) bp::throw_error_already_set();
    bp::object owned_points{bp::handle<>(point_values)};
    PyObject* body_values = PyArray_FROM_OTF(bodies.ptr(), NPY_INT64, NPY_ARRAY_CARRAY_RO);
    if (!body_values) bp::throw_error_already_set();
    bp::object owned_bodies{bp::handle<>(body_values)};
    auto* p = reinterpret_cast<PyArrayObject*>(point_values);
    auto* b = reinterpret_cast<PyArrayObject*>(body_values);
    if (PyArray_NDIM(p) != 2 || PyArray_DIM(p, 1) != 3 || PyArray_NDIM(b) != 1 || PyArray_DIM(p, 0) != PyArray_DIM(b, 0)) {
        PyErr_SetString(PyExc_ValueError, "Expected N by 3 points and N body indices"); bp::throw_error_already_set();
    }
    const npy_intp count = PyArray_DIM(p, 0);
    const auto* point_data = static_cast<const double*>(PyArray_DATA(p));
    const auto* body_data = static_cast<const npy_int64*>(PyArray_DATA(b));
    for (npy_intp i = 0; i < count; ++i) if (body_data[i] < 0 || body_data[i] >= m->nbody) {
        PyErr_SetString(PyExc_IndexError, "Collision Jacobian body index is out of range"); bp::throw_error_already_set();
    }
    npy_intp shape[] = {count, 3, m->nv};
    PyObject* result = PyArray_SimpleNew(3, shape, NPY_DOUBLE);
    if (!result) bp::throw_error_already_set();
    bp::object output{bp::handle<>(result)};
    auto* jacobian = static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(result)));
    for (npy_intp i = 0; i < count; ++i) mj_jac(m, d, jacobian + 3 * m->nv * i, nullptr, point_data + 3 * i, static_cast<int>(body_data[i]));
    return output;
}

bp::object winding_matrix(bp::object value, int dtype) {
    PyObject* raw = PyArray_FROM_OTF(value.ptr(), dtype, NPY_ARRAY_CARRAY_RO);
    if (!raw) bp::throw_error_already_set();
    bp::object result{bp::handle<>(raw)};
    auto* array = reinterpret_cast<PyArrayObject*>(raw);
    if (PyArray_NDIM(array) != 2 || PyArray_DIM(array, 1) != 3) { PyErr_SetString(PyExc_ValueError, "Expected N by 3 array"); bp::throw_error_already_set(); }
    return result;
}
class WindingCache : boost::noncopyable {
    igl::FastWindingNumberBVH tree;
public:
    WindingCache(bp::object vertices, bp::object faces) {
        auto v = winding_matrix(vertices, NPY_DOUBLE), f = winding_matrix(faces, NPY_INT64);
        auto* va = reinterpret_cast<PyArrayObject*>(v.ptr()); auto* fa = reinterpret_cast<PyArrayObject*>(f.ptr());
        Eigen::Map<const Eigen::Matrix<double,Eigen::Dynamic,3,Eigen::RowMajor>> V(static_cast<double*>(PyArray_DATA(va)), PyArray_DIM(va,0), 3);
        Eigen::Map<const Eigen::Matrix<npy_int64,Eigen::Dynamic,3,Eigen::RowMajor>> F(static_cast<npy_int64*>(PyArray_DATA(fa)), PyArray_DIM(fa,0), 3);
        if (!V.rows() || !F.rows() || !V.allFinite() || F.minCoeff() < 0 || F.maxCoeff() >= V.rows()) { PyErr_SetString(PyExc_ValueError, "Invalid winding mesh"); bp::throw_error_already_set(); }
        igl::fast_winding_number(V,F,2,tree);
    }
    bp::object query(bp::object points) const {
        auto owned = winding_matrix(points, NPY_DOUBLE); auto* p = reinterpret_cast<PyArrayObject*>(owned.ptr());
        npy_intp n = PyArray_DIM(p,0);
        Eigen::Map<const Eigen::Matrix<double,Eigen::Dynamic,3,Eigen::RowMajor>> Q(static_cast<double*>(PyArray_DATA(p)),n,3);
        if (!Q.allFinite()) { PyErr_SetString(PyExc_ValueError, "Nonfinite winding query"); bp::throw_error_already_set(); }
        PyObject* raw = PyArray_SimpleNew(1,&n,NPY_DOUBLE); if (!raw) bp::throw_error_already_set(); bp::object result{bp::handle<>(raw)};
        Eigen::VectorXd W; igl::fast_winding_number(tree,2.f,Q,W);
        std::copy(W.data(), W.data()+n, static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(raw))));
        return result;
    }
};

BOOST_PYTHON_MODULE(_collision_batch) {
    if (_import_array() < 0) bp::throw_error_already_set();
    if (mj_version() != mjVERSION_HEADER) { PyErr_SetString(PyExc_RuntimeError, "MuJoCo header and runtime versions differ"); bp::throw_error_already_set(); }
    bp::def("contact_arrays", contact_arrays);
    bp::def("point_jacobians", point_jacobians);
    bp::def("convex_distances", convex_distances);
    bp::class_<WindingCache, boost::noncopyable>("WindingCache", bp::init<bp::object,bp::object>()).def("query", &WindingCache::query);
}
