package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Copper rockfish, Kupfer-Felsenbarsch, sébaste cuivré. */
public class CopperRockfish extends WildFish
{
    public CopperRockfish(EntityType<? extends CopperRockfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COPPER_ROCKFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.copper_rockfish.";
    }
}
