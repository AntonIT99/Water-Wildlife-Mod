package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Mediterranean parrotfish, Europäischer Papageifisch, poisson-perroquet. The only parrotfish of Europe, whose females are the colourful ones. */
public class MediterraneanParrotfish extends WildFish
{
    public MediterraneanParrotfish(EntityType<? extends MediterraneanParrotfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MEDITERRANEAN_PARROTFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.mediterranean_parrotfish.";
    }
}
