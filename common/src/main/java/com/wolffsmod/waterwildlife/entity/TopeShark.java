package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Tope shark, Hundshai, requin-hâ. A slim, long-snouted wanderer with a big notched tail lobe. */
public class TopeShark extends WildFish
{
    public TopeShark(EntityType<? extends TopeShark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.TOPE_SHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.tope_shark.";
    }
}
