// anya2_opencv.cpp -- the OpenCV calls camera registration makes, line for
// line the same as ios/.../Sources/Anya2OpenCV/Anya2OpenCV.mm, behind JNI for
// com.build2launch.anyatennis.analysis.NativeOpenCv. Every entry point catches
// cv::Exception: an OpenCV assertion must never end the app.
#include <jni.h>

#include <cstdint>
#include <vector>

#include <opencv2/opencv.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/flann.hpp>

namespace {

jbyteArray bytes(JNIEnv *env, const void *data, size_t length) {
    jbyteArray out = env->NewByteArray((jsize)length);
    if (out && length) env->SetByteArrayRegion(out, 0, (jsize)length, (const jbyte *)data);
    return out;
}

jdoubleArray matrix(JNIEnv *env, const cv::Mat &m) {
    cv::Mat as64;
    m.convertTo(as64, CV_64F);
    jdoubleArray out = env->NewDoubleArray(9);
    if (out) env->SetDoubleArrayRegion(out, 0, 9, as64.ptr<double>());
    return out;
}

}  // namespace

extern "C" {

// Returns [points as float bytes (count*2*4)] + [descriptors (count*32)] as two
// arrays in an Object[2], or null when ORB found nothing.
JNIEXPORT jobjectArray JNICALL
Java_com_build2launch_anyatennis_analysis_NativeOpenCv_nativeOrbFeatures(JNIEnv *env, jclass, jbyteArray gray, jint width,
                                                                   jint height, jint maxFeatures) {
    try {
        std::vector<cv::KeyPoint> keypoints;
        cv::Mat descriptors;
        {
            std::vector<uint8_t> copy((size_t)width * height);
            env->GetByteArrayRegion(gray, 0, width * height, (jbyte *)copy.data());
            cv::Mat image(height, width, CV_8U, copy.data());
            cv::Ptr<cv::ORB> orb = cv::ORB::create(maxFeatures);
            orb->detectAndCompute(image, cv::noArray(), keypoints, descriptors);
        }
        if (descriptors.empty()) return nullptr;
        std::vector<float> points(keypoints.size() * 2);
        for (size_t i = 0; i < keypoints.size(); i++) {
            points[2 * i] = keypoints[i].pt.x;
            points[2 * i + 1] = keypoints[i].pt.y;
        }
        cv::Mat packed = descriptors.isContinuous() ? descriptors : descriptors.clone();
        jobjectArray out = env->NewObjectArray(2, env->FindClass("[B"), nullptr);
        env->SetObjectArrayElement(out, 0, bytes(env, points.data(), points.size() * sizeof(float)));
        env->SetObjectArrayElement(out, 1, bytes(env, packed.data, packed.total()));
        return out;
    } catch (const cv::Exception &) {
        return nullptr;
    }
}

// (query index, train index) pairs, flattened, that pass Lowe's ratio test.
JNIEXPORT jintArray JNICALL
Java_com_build2launch_anyatennis_analysis_NativeOpenCv_nativeRatioMatches(JNIEnv *env, jclass, jbyteArray query,
                                                                    jbyteArray train, jboolean approximate,
                                                                    jdouble ratio) {
    std::vector<int32_t> out;
    try {
        std::vector<uint8_t> q((size_t)env->GetArrayLength(query)), t((size_t)env->GetArrayLength(train));
        env->GetByteArrayRegion(query, 0, (jsize)q.size(), (jbyte *)q.data());
        env->GetByteArrayRegion(train, 0, (jsize)t.size(), (jbyte *)t.data());
        cv::Mat qm((int)(q.size() / 32), 32, CV_8U, q.data()), tm((int)(t.size() / 32), 32, CV_8U, t.data());
        std::vector<std::vector<cv::DMatch>> pairs;
        if (approximate) {
            cv::FlannBasedMatcher matcher(cv::makePtr<cv::flann::LshIndexParams>(6, 12, 1),
                                          cv::makePtr<cv::flann::SearchParams>(32));
            matcher.knnMatch(qm, tm, pairs, 2);
        } else {
            cv::BFMatcher matcher(cv::NORM_HAMMING);
            matcher.knnMatch(qm, tm, pairs, 2);
        }
        for (const auto &pair : pairs) {
            if (pair.size() < 2) continue;
            if (pair[0].distance < ratio * pair[1].distance) {
                out.push_back(pair[0].queryIdx);
                out.push_back(pair[0].trainIdx);
            }
        }
    } catch (const cv::Exception &) {
        out.clear();
    }
    jintArray result = env->NewIntArray((jsize)out.size());
    if (result && !out.empty()) env->SetIntArrayRegion(result, 0, (jsize)out.size(), out.data());
    return result;
}

// Object[2] = {double[9] matrix, byte[] inlier mask}, or null.
JNIEXPORT jobjectArray JNICALL
Java_com_build2launch_anyatennis_analysis_NativeOpenCv_nativeRansacHomography(JNIEnv *env, jclass, jfloatArray source,
                                                                        jfloatArray destination, jdouble threshold,
                                                                        jint maxIterations, jdouble confidence) {
    try {
        std::vector<float> s((size_t)env->GetArrayLength(source)), d((size_t)env->GetArrayLength(destination));
        env->GetFloatArrayRegion(source, 0, (jsize)s.size(), s.data());
        env->GetFloatArrayRegion(destination, 0, (jsize)d.size(), d.data());
        cv::Mat sm((int)(s.size() / 2), 1, CV_32FC2, s.data()), dm((int)(d.size() / 2), 1, CV_32FC2, d.data());
        cv::Mat mask;
        cv::Mat H = cv::findHomography(sm, dm, cv::RANSAC, threshold, mask, maxIterations, confidence);
        if (H.empty() || mask.empty()) return nullptr;
        cv::Mat packed = mask.isContinuous() ? mask : mask.clone();
        jobjectArray out = env->NewObjectArray(2, env->FindClass("java/lang/Object"), nullptr);
        env->SetObjectArrayElement(out, 0, matrix(env, H));
        env->SetObjectArrayElement(out, 1, bytes(env, packed.data, packed.total()));
        return out;
    } catch (const cv::Exception &) {
        return nullptr;
    }
}

JNIEXPORT jdoubleArray JNICALL
Java_com_build2launch_anyatennis_analysis_NativeOpenCv_nativeLeastSquaresHomography(JNIEnv *env, jclass,
                                                                              jdoubleArray source,
                                                                              jdoubleArray target) {
    try {
        std::vector<double> s((size_t)env->GetArrayLength(source)), t((size_t)env->GetArrayLength(target));
        env->GetDoubleArrayRegion(source, 0, (jsize)s.size(), s.data());
        env->GetDoubleArrayRegion(target, 0, (jsize)t.size(), t.data());
        cv::Mat sm((int)(s.size() / 2), 1, CV_64FC2, s.data()), tm((int)(t.size() / 2), 1, CV_64FC2, t.data());
        cv::Mat H = cv::findHomography(sm, tm, 0);
        return H.empty() ? nullptr : matrix(env, H);
    } catch (const cv::Exception &) {
        return nullptr;
    }
}

JNIEXPORT jbyteArray JNICALL
Java_com_build2launch_anyatennis_analysis_NativeOpenCv_nativeCourtMask(JNIEnv *env, jclass, jintArray corners, jint width,
                                                                 jint height, jint pad) {
    try {
        if (env->GetArrayLength(corners) != 8 || width <= 0 || height <= 0) return env->NewByteArray(0);
        int32_t c[8];
        env->GetIntArrayRegion(corners, 0, 8, (jint *)c);
        cv::Mat mask = cv::Mat::zeros(height, width, CV_8U);
        cv::Mat quad(4, 1, CV_32SC2, c);
        cv::fillConvexPoly(mask, quad, cv::Scalar(255));
        int k = 2 * pad + 1;
        cv::dilate(mask, mask, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(k, k)));
        return bytes(env, mask.data, mask.total());
    } catch (const cv::Exception &) {
        return env->NewByteArray(0);
    }
}

}  // extern "C"
