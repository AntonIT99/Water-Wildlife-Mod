package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.ecology.WaterEvent;
import com.wolffsmod.waterwildlife.entity.Attendance;
import com.wolffsmod.waterwildlife.entity.WildFish;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.tags.FluidTags;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.level.biome.Climate;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/** Leads eels down the river, towards the sea. */
public class EelGoal extends Goal
{
    private static final double SPEED = 1.8;
    private static final int DIRECTIONS = 8;
    /** So far ahead it feels where the sea is, in blocks. */
    private static final int FORESIGHT = 160;
    private static final int STEP = 10;
    /** A river bends, so the way may lead aside, but never back. In radians. */
    private static final double[] TURNS = {0.0, 0.4, -0.4, 0.8, -0.8, 1.2, -1.2, 1.6, -1.6};
    private static final int LONGEST_WAY = 200;
    private static final int PAUSE = 60;

    private final WildFish eel;
    private double course = Double.NaN;
    @Nullable
    private Vec3 next;
    private int untilNext;
    private int pause;

    public EelGoal(WildFish eel)
    {
        this.eel = eel;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        Attendance attendance = this.eel.attendance();
        if (attendance == null || attendance.isOver() || attendance.event() != WaterEvent.EEL_NIGHT || !this.eel.isInWater() || this.pause > 0 && this.pause-- > 0)
            return false;
        this.next = ahead();
        if (this.next == null)
            this.pause = reducedTickDelay(PAUSE);
        return this.next != null;
    }

    @Override
    public boolean canContinueToUse()
    {
        Attendance attendance = this.eel.attendance();
        return this.next != null && attendance != null && !attendance.isOver() && this.eel.isInWater();
    }

    @Override
    public void start()
    {
        go();
    }

    private void go()
    {
        this.untilNext = adjustedTickDelay(LONGEST_WAY);
        this.eel.goTo(this.next, SPEED);
    }

    @Override
    public void tick()
    {
        if (this.untilNext-- > 0 && !this.eel.getNavigation().isDone())
            return;
        this.next = ahead();
        if (this.next == null)
            this.pause = reducedTickDelay(PAUSE);
        else
            go();
    }

    @Override
    public void stop()
    {
        this.eel.halt();
        this.next = null;
    }

    /** Along the river a little closer to the sea, or null if there is no water that way. */
    @Nullable
    private Vec3 ahead()
    {
        if (Double.isNaN(this.course) || this.eel.getRandom().nextInt(DIRECTIONS) == 0)
            this.course = toTheSea();
        for (double turn : TURNS)
        {
            double angle = this.course + turn;
            Vec3 place = this.eel.position().add(Math.cos(angle) * STEP, 0.0, Math.sin(angle) * STEP);
            // Rivers of the game have no slope, but their bottom is uneven.
            for (int up = 0; up <= 2; up++)
            {
                BlockPos pos = BlockPos.containing(place.x, place.y + up, place.z);
                if (this.eel.level().isLoaded(pos) && this.eel.level().getFluidState(pos).is(FluidTags.WATER))
                    return Vec3.atCenterOf(pos);
            }
        }
        // A dead end, or a lake it has crossed. It tries another way next time.
        this.course += Math.PI / 2.0;
        return null;
    }

    /** The world was made from noise that says how far inland a place is. It falls towards the sea. */
    private double toTheSea()
    {
        Climate.Sampler sampler = ((ServerLevel) this.eel.level()).getChunkSource().randomState().sampler();
        double best = 0.0;
        double lowest = Double.MAX_VALUE;
        double highest = -Double.MAX_VALUE;
        for (int i = 0; i < DIRECTIONS; i++)
        {
            double angle = i * 2.0 * Math.PI / DIRECTIONS;
            int x = Mth.floor(this.eel.getX() + Math.cos(angle) * FORESIGHT) >> 2;
            int z = Mth.floor(this.eel.getZ() + Math.sin(angle) * FORESIGHT) >> 2;
            double inland = sampler.sample(x, this.eel.getBlockY() >> 2, z).continentalness();
            highest = Math.max(highest, inland);
            if (inland < lowest)
            {
                lowest = inland;
                best = angle;
            }
        }
        // In a flat world every place is the same. There all eels of an event at least go one way.
        return highest > lowest ? best : (this.eel.attendance().number() & 7L) * Math.PI / 4.0;
    }
}
