package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Big-scale sand smelt, Kleiner Ährenfisch, joël. Glittering shoals in the shallowest water. */
public class BigScaleSandSmelt extends WildFish
{
    public BigScaleSandSmelt(EntityType<? extends BigScaleSandSmelt> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BIG_SCALE_SAND_SMELT;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.big_scale_sand_smelt.";
    }
}
