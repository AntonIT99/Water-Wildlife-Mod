package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** European eel, Europäischer Aal, anguille d'Europe. Lives in fresh water for years and spawns once, in the Sargasso Sea. */
public class EuropeanEel extends WildFish
{
    public EuropeanEel(EntityType<? extends EuropeanEel> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EUROPEAN_EEL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.european_eel.";
    }
}
