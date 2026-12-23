package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Golden shiner, méné jaune. Large shoals among water plants; many hunters live on them. */
public class GoldenShiner extends WildFish
{
    public GoldenShiner(EntityType<? extends GoldenShiner> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GOLDEN_SHINER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.golden_shiner.";
    }
}
