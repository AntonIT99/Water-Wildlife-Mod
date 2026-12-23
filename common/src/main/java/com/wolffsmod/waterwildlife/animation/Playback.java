package com.wolffsmod.waterwildlife.animation;

import org.jetbrains.annotations.Nullable;

/**
 * What one animal is seen doing: the movement that plays, the one it is blended from, and how far its mouth
 * is open. It takes the place of GeckoLib's controllers, which cost as much as drawing the animal.
 */
public final class Playback
{
    /** How long one movement takes to blend into the next, in ticks. */
    static final float BLEND_TICKS = 5.0F;
    /** A strike is over in three ticks. */
    static final float MOUTH_TICKS = 2.0F;
    private static final double TICKS_PER_SECOND = 20.0;
    /** Longer than any movement, so that animals start anywhere in it. */
    private static final double MOST_AHEAD = 200.0;
    private static final double GOLDEN_RATIO = 0.618033988749895;

    private final double ahead;
    @Nullable
    private ClipSet clips;
    private Clip current = Clip.NONE;
    /** The pose at the last change of movement, until it has faded away. */
    private float @Nullable [] left;
    private double changed;
    private double seen;
    private float mouth;

    /** Animals of different ids are out of step, or a shoal would beat its tails in unison. */
    public Playback(int id)
    {
        this.ahead = id * GOLDEN_RATIO % 1.0 * MOST_AHEAD;
    }

    /**
     * Writes how the animal is posed now.
     *
     * @param openMouth
     *            the clip to play on top while its mouth is open, or null if it cannot open it
     * @param ticks
     *            the age of the animal
     */
    public void pose(ClipSet clips, String movement, @Nullable String openMouth, boolean mouthOpen, double ticks, float[] pose)
    {
        Clip next = clips.get(movement);
        if (this.clips != clips) // seen for the first time, or the files were loaded again
        {
            this.clips = clips;
            this.current = next;
            this.left = null;
            this.mouth = mouthOpen ? 1.0F : 0.0F;
        }
        else if (this.current != next)
        {
            float[] now = clips.newPose();
            move(ticks, now);
            this.left = now;
            this.changed = ticks;
            this.current = next;
        }
        move(ticks, pose);
        if (openMouth != null)
            gape(clips.get(openMouth), mouthOpen, ticks, pose);
        this.seen = ticks;
    }

    private void move(double ticks, float[] pose)
    {
        Clip.rest(pose);
        this.current.apply(seconds(ticks), 1.0F, pose);
        if (this.left == null)
            return;
        float share = (float) (ticks - this.changed) / BLEND_TICKS;
        if (share >= 1.0F)
        {
            this.left = null;
            return;
        }
        for (int i = 0; i < pose.length; i++)
            pose[i] = this.left[i] + share * (pose[i] - this.left[i]);
    }

    private void gape(Clip clip, boolean open, double ticks, float[] pose)
    {
        float step = (float) (ticks - this.seen) / MOUTH_TICKS;
        this.mouth = open ? Math.min(this.mouth + step, 1.0F) : Math.max(this.mouth - step, 0.0F);
        if (this.mouth > 0.0F)
            clip.apply(seconds(ticks), this.mouth, pose);
    }

    private double seconds(double ticks)
    {
        return (ticks + this.ahead) / TICKS_PER_SECOND;
    }
}
