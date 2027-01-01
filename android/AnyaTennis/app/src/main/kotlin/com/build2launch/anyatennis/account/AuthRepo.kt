// AuthRepo.kt -- who the user is: Firebase Auth on project anya-tennis-61658,
// the same accounts as desktop and iOS. Google through Credential Manager, Apple
// through Firebase's OAuthProvider("apple.com") web flow, and email/password.
// "Use on a computer" links an email+password credential to an Apple or Google
// account, so the user can sign into desktop (which has no Apple sign-in).
package com.build2launch.anyatennis.account

import android.app.Activity
import android.content.Context
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.credentials.ClearCredentialStateRequest
import androidx.credentials.CredentialManager
import androidx.credentials.CustomCredential
import androidx.credentials.GetCredentialRequest
import androidx.credentials.exceptions.GetCredentialCancellationException
import androidx.credentials.exceptions.NoCredentialException
import com.build2launch.anyatennis.BuildConfig
import com.google.android.libraries.identity.googleid.GetSignInWithGoogleOption
import com.google.android.libraries.identity.googleid.GoogleIdTokenCredential
import com.google.firebase.FirebaseApp
import com.google.firebase.FirebaseNetworkException
import com.google.firebase.auth.EmailAuthProvider
import com.google.firebase.auth.FirebaseAuth
import com.google.firebase.auth.FirebaseAuthException
import com.google.firebase.auth.FirebaseAuthInvalidCredentialsException
import com.google.firebase.auth.FirebaseAuthInvalidUserException
import com.google.firebase.auth.FirebaseAuthUserCollisionException
import com.google.firebase.auth.FirebaseAuthWeakPasswordException
import com.google.firebase.auth.FirebaseUser
import com.google.firebase.auth.GoogleAuthProvider
import com.google.firebase.auth.OAuthProvider
import kotlinx.coroutines.tasks.await

class AuthRepo(private val context: Context) {
    /** False in a debug build without google-services.json: sign-in and Premium are off. */
    val available: Boolean = BuildConfig.FIREBASE_CONFIGURED && runCatching { FirebaseApp.getApps(context).isNotEmpty() }.getOrDefault(false)

    private val auth: FirebaseAuth? = if (available) FirebaseAuth.getInstance() else null

    var user by mutableStateOf<FirebaseUser?>(auth?.currentUser)
        private set

    init {
        auth?.addAuthStateListener { user = it.currentUser }
    }

    val uid: String? get() = user?.uid
    val email: String? get() = user?.email
    /** "Sam Player" from a Google or Apple account; null for an email sign-up. */
    val name: String? get() = user?.displayName?.trim()?.ifEmpty { null }
    /** "Hi, Sam" for the home page; null when signed out. */
    val greeting: String? get() = user?.let { AccountNames.greeting(it.displayName, it.email) }
    val projectId: String? get() = if (available) FirebaseApp.getInstance().options.projectId else null

    /** The account can already sign into desktop with a password. */
    val hasPassword: Boolean get() = user?.providerData?.any { it.providerId == EmailAuthProvider.PROVIDER_ID } == true
    val needsEmailVerification: Boolean get() = hasPassword && user?.isEmailVerified == false

    /** A friendly sign-in failure; `Cancelled` is silent. */
    class Failure(message: String) : Exception(message)
    object Cancelled : Exception("cancelled") { private fun readResolve(): Any = Cancelled }

    // ── Google ────────────────────────────────────────────────────────────

    suspend fun signInWithGoogle(activity: Activity) {
        val auth = requireAuth()
        // The web client id the google-services plugin writes into resources.
        val id = activity.resources.getIdentifier("default_web_client_id", "string", activity.packageName)
        if (id == 0) throw Failure("Google sign-in isn't set up in this build.")
        val option = GetSignInWithGoogleOption.Builder(activity.getString(id)).build()
        val result = try {
            CredentialManager.create(activity).getCredential(activity, GetCredentialRequest.Builder().addCredentialOption(option).build())
        } catch (e: GetCredentialCancellationException) {
            throw Cancelled
        } catch (e: NoCredentialException) {
            throw Failure("No Google account is set up on this phone. Add one in Settings, or use email.")
        }
        val credential = result.credential
        if (credential !is CustomCredential || credential.type != GoogleIdTokenCredential.TYPE_GOOGLE_ID_TOKEN_CREDENTIAL) {
            throw Failure("Google returned an unexpected credential.")
        }
        val idToken = GoogleIdTokenCredential.createFrom(credential.data).idToken
        friendly { auth.signInWithCredential(GoogleAuthProvider.getCredential(idToken, null)).await() }
    }

    // ── Apple (a Custom Tab, through Firebase) ────────────────────────────

    suspend fun signInWithApple(activity: Activity) {
        val auth = requireAuth()
        val provider = OAuthProvider.newBuilder("apple.com").setScopes(listOf("email", "name")).build()
        friendly {
            // A flow that was already under way when the activity was recreated.
            val pending = auth.pendingAuthResult
            if (pending != null) pending.await() else auth.startActivityForSignInWithProvider(activity, provider).await()
        }
    }

    // ── email and password ────────────────────────────────────────────────

    suspend fun signIn(email: String, password: String) {
        val auth = requireAuth()
        friendly { auth.signInWithEmailAndPassword(email.trim(), password).await() }
    }

    suspend fun createAccount(email: String, password: String) {
        val auth = requireAuth()
        val result = friendly { auth.createUserWithEmailAndPassword(email.trim(), password).await() }
        runCatching { result.user?.sendEmailVerification()?.await() }
    }

    suspend fun sendPasswordReset(email: String) {
        val auth = requireAuth()
        friendly { auth.sendPasswordResetEmail(email.trim()).await() }
    }

    suspend fun resendVerification() {
        friendly { user?.sendEmailVerification()?.await() }
    }

    /** "Use on a computer": add an email+password to this (Apple or Google) account. */
    suspend fun linkPassword(password: String) {
        val user = user ?: throw Failure("Sign in first.")
        val email = user.email ?: throw Failure("This account has no email address to sign in with.")
        friendly { user.linkWithCredential(EmailAuthProvider.getCredential(email, password)).await() }
        runCatching { user.reload().await() }
        this.user = auth?.currentUser
    }

    /** An unconfirmed email account: reload it, and if the link has since been tapped, refresh the token so the server sees it. */
    suspend fun reloadIfUnverified() {
        val current = user ?: return
        if (!needsEmailVerification) return
        runCatching { current.reload().await() }
        user = auth?.currentUser
        if (user?.isEmailVerified == true) runCatching { current.getIdToken(true).await() }
    }

    /** A fresh ID token, so a new custom claim (after a purchase or a grant) is in it. */
    suspend fun idToken(forceRefresh: Boolean): String? = user?.getIdToken(forceRefresh)?.await()?.token

    suspend fun signOut() {
        auth?.signOut()
        runCatching { CredentialManager.create(context).clearCredentialState(ClearCredentialStateRequest()) }
    }

    private fun requireAuth(): FirebaseAuth = auth ?: throw Failure("Sign-in isn't set up in this build.")

    private suspend fun <T> friendly(block: suspend () -> T): T = try {
        block()
    } catch (e: FirebaseNetworkException) {
        throw Failure("No internet connection. Connect and try again.")
    } catch (e: FirebaseAuthWeakPasswordException) {
        throw Failure("Choose a longer password (at least 6 characters).")
    } catch (e: FirebaseAuthUserCollisionException) {
        throw Failure(when (e.errorCode) {
            "ERROR_EMAIL_ALREADY_IN_USE" -> "An account with that email already exists. Sign in instead."
            "ERROR_CREDENTIAL_ALREADY_IN_USE" -> "That email already belongs to another Anya account."
            else -> "That email is already used by another sign-in method. Sign in with that one."
        })
    } catch (e: FirebaseAuthInvalidUserException) {
        throw Failure("No account with that email, or it was disabled.")
    } catch (e: FirebaseAuthInvalidCredentialsException) {
        throw Failure(if (e.errorCode == "ERROR_INVALID_EMAIL") "That doesn't look like an email address." else "The email or password is wrong.")
    } catch (e: FirebaseAuthException) {
        if (e.errorCode == "ERROR_WEB_CONTEXT_CANCELED") throw Cancelled
        if (e.errorCode == "ERROR_REQUIRES_RECENT_LOGIN") throw Failure("For your security, sign out and sign in again first.")
        Log.w(TAG, "auth failed: ${e.errorCode}", e)
        throw Failure(e.message ?: "Sign-in failed.")
    }

    companion object { private const val TAG = "AnyaAuth" }
}
