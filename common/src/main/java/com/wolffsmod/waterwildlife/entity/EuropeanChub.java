package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** European chub, Döbel, chevesne. A strong fish of the current that eats almost anything. */
public class EuropeanChub extends WildFish
{
    public EuropeanChub(EntityType<? extends EuropeanChub> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EUROPEAN_CHUB;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.european_chub.";
    }
}
