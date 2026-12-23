package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Asian sheepshead wrasse or kobudai, Asiatischer Schafskopf, labre à tête de mouton asiatique. Old males carry a huge bulge on the forehead. */
public class AsianSheepsheadWrasse extends WildFish
{
    public AsianSheepsheadWrasse(EntityType<? extends AsianSheepsheadWrasse> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ASIAN_SHEEPSHEAD_WRASSE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.asian_sheepshead_wrasse.";
    }
}
