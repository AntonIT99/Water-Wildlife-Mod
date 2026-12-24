package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Striped bass, Felsenbarsch, bar rayé. Hunts along the surf and enters rivers to spawn. */
public class StripedBass extends WildFish
{
    public StripedBass(EntityType<? extends StripedBass> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.STRIPED_BASS;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.striped_bass.";
    }
}
