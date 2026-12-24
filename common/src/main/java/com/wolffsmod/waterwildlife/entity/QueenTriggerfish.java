package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Queen triggerfish, Königin-Drückerfisch, baliste royal. Blue lines on the face and long fin tips. */
public class QueenTriggerfish extends WildFish
{
    public QueenTriggerfish(EntityType<? extends QueenTriggerfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.QUEEN_TRIGGERFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.queen_triggerfish.";
    }
}
