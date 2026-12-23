package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Golden dorado, Goldsalmler, dorado. The golden hunter of the Paraná. */
public class GoldenDorado extends WildFish
{
    public GoldenDorado(EntityType<? extends GoldenDorado> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GOLDEN_DORADO;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.golden_dorado.";
    }
}
