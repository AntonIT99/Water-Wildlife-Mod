package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Sperm whale, Pottwal, cachalot. The largest hunter with teeth. Females live in groups, and the much larger old males alone. */
public class SpermWhale extends WildFish
{
    public SpermWhale(EntityType<? extends SpermWhale> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SPERM_WHALE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.sperm_whale.";
    }
}
