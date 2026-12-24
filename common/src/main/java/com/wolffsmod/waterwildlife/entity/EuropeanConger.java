package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** European conger, Meeraal, congre. Huge grey eel of rocks and wrecks. */
public class EuropeanConger extends WildFish
{
    public EuropeanConger(EntityType<? extends EuropeanConger> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EUROPEAN_CONGER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.european_conger.";
    }
}
