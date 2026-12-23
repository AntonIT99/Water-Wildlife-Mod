package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Pond loach, Ostasiatischer Schlammpeitzger, loche asiatique. Lies on muddy ground and comes up to swallow air. */
public class PondLoach extends WildFish
{
    public PondLoach(EntityType<? extends PondLoach> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.POND_LOACH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.pond_loach.";
    }
}
