package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Ocean sunfish, Mondfisch, poisson-lune. A swimming head, taller than long. */
public class OceanSunfish extends WildFish
{
    public OceanSunfish(EntityType<? extends OceanSunfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.OCEAN_SUNFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.ocean_sunfish.";
    }
}
