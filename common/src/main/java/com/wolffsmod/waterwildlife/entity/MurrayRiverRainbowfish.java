package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Murray River rainbowfish, Rotgesprenkelter Regenbogenfisch, poisson arc-en-ciel de Murray. The shoals among these fish. */
public class MurrayRiverRainbowfish extends WildFish
{
    public MurrayRiverRainbowfish(EntityType<? extends MurrayRiverRainbowfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MURRAY_RIVER_RAINBOWFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.murray_river_rainbowfish.";
    }
}
