package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Sea lamprey, Meerneunauge, lamproie marine. Sucks itself to larger fish and drinks their blood. */
public class SeaLamprey extends WildFish
{
    public SeaLamprey(EntityType<? extends SeaLamprey> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SEA_LAMPREY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.sea_lamprey.";
    }
}
