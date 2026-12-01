// RecordingService.kt -- keeps the app working while the screen is off or another
// app is in front. It owns nothing; the match and the camera live in AppModel.
//   recording   type camera|microphone, an ongoing "Recording" notification with
//               a Stop action; from the start of a part to its end
//   finishing   type mediaProcessing (Android 15+, else dataSync), "Making the
//               reel"; from Stop until the reel is cut. Without it Android
//               freezes a backgrounded app within seconds and analysis stalls
//               (iOS gets a background grace period here; Android gives none).
package com.build2launch.anyatennis.app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import com.build2launch.anyatennis.BuildConfig
import com.build2launch.anyatennis.R
import com.build2launch.anyatennis.storage.MatchStore

class RecordingService : Service() {
    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            AnyaTennisApp.model.stopFromNotification()
            return START_NOT_STICKY
        }
        // DEBUG only: re-run Finish on a match without bringing the app to the front:
        // adb shell am start-foreground-service -n com.build2launch.anyatennis/.app.RecordingService
        //   -a com.build2launch.anyatennis.REFINISH --es id <match id>
        val refinish = BuildConfig.DEBUG && intent?.action == ACTION_REFINISH
        val finishing = intent?.action == ACTION_FINISHING || refinish
        val manager = getSystemService(NotificationManager::class.java)
        manager.createNotificationChannel(NotificationChannel(CHANNEL, "Recording", NotificationManager.IMPORTANCE_LOW))
        val open = PendingIntent.getActivity(this, 0, Intent(this, MainActivity::class.java)
            .addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP), PendingIntent.FLAG_IMMUTABLE)
        val stop = PendingIntent.getService(this, 1, Intent(this, RecordingService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_IMMUTABLE)
        val builder = NotificationCompat.Builder(this, CHANNEL)
            .setSmallIcon(R.drawable.ic_recording)
            .setOngoing(true)
            .setContentIntent(open)
        if (finishing) {
            builder.setContentTitle("Making the reel").setContentText("Anya Tennis is finishing the analysis and cutting the reel.")
        } else {
            builder.setContentTitle("Recording the match").setContentText("Anya Tennis is recording. Tap Stop when the match ends.")
                .addAction(0, "Stop and make the reel", stop)
        }
        val notification: Notification = builder.build()
        if (finishing) {
            val type = if (Build.VERSION.SDK_INT >= 35) ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROCESSING
                       else ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
            startForeground(NOTIFICATION, notification, type)
            if (refinish) {
                val manifest = intent?.getStringExtra("id")?.let { runCatching { MatchStore.load(it) }.getOrNull() }
                if (manifest != null) AnyaTennisApp.model.finish(manifest) else stopSelf()
            }
            return START_NOT_STICKY
        }
        val microphone = ContextCompat.checkSelfPermission(this, android.Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED
        val types = ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA or
            (if (microphone) ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE else 0)
        startForeground(NOTIFICATION, notification, types)
        return START_NOT_STICKY
    }

    companion object {
        private const val CHANNEL = "recording"
        private const val NOTIFICATION = 1
        private const val ACTION_STOP = "com.build2launch.anyatennis.STOP"
        private const val ACTION_FINISHING = "com.build2launch.anyatennis.FINISHING"
        private const val ACTION_REFINISH = "com.build2launch.anyatennis.REFINISH"

        fun start(context: Context) {
            ContextCompat.startForegroundService(context, Intent(context, RecordingService::class.java))
        }

        /** Switch to (or start as) the finishing service: analysis and the reel continue in the background. */
        fun finishing(context: Context) {
            runCatching {
                ContextCompat.startForegroundService(context, Intent(context, RecordingService::class.java).setAction(ACTION_FINISHING))
            }
        }

        fun stop(context: Context) {
            context.stopService(Intent(context, RecordingService::class.java))
        }
    }
}
