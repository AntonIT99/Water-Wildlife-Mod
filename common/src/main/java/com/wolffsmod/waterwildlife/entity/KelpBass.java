package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Kelp bass or calico bass, Kelp-Sägebarsch, serran des algues. Hunts among the kelp. */
public class KelpBass extends WildFish
{
    public KelpBass(EntityType<? extends KelpBass> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.KELP_BASS;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.kelp_bass.";
    }
}
