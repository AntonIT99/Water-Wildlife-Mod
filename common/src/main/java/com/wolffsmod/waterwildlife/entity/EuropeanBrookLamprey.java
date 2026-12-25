package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** European brook lamprey, Bachneunauge, lamproie de Planer. A lamprey that never bites. */
public class EuropeanBrookLamprey extends WildFish
{
    public EuropeanBrookLamprey(EntityType<? extends EuropeanBrookLamprey> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EUROPEAN_BROOK_LAMPREY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.european_brook_lamprey.";
    }
}
